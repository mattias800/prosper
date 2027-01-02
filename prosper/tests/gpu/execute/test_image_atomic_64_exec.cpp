// IMAGE_ATOMIC_UMAX on an R32G32_UINT image: one 64-bit texel, depth in the high word, as Unreal's
// Nanite rasterizes; IMAGE_ATOMIC_OR on an R32_UINT volume, as its Lumen marks voxels. Runs through the live compute backend, so staging, detile and write-back are real.
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace {

using namespace prosper::gpu;

constexpr uint32_t kLanes = 64, kWidth = 32,
                   kHeight = 2;   // 256-byte rows: linear needs no padding

// Lanes 2i and 2i + 1 meet at texel (i & 15, i >> 4) with {100 - lane, 7 + (lane & 1)}: the odd one
// is the larger 64-bit value, the even one has the larger low word. Stores what each got back.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization): runs before main, single-threaded
const std::vector<uint32_t> kProgram = {
    0x2c020081u, 0x3604028fu, 0x2c060284u, 0x4c0800ffu, 0x00000064u, 0x360a0081u, 0x4a0a0a87u,
    0xf05c2308u, 0x00020402u,   // image_atomic_umax v[4:5], v[2:3], s[8:15] dmask:0x3 2D glc
    0xbf8c3f70u, 0x4a0c00c0u, 0xe0702000u, 0x80000400u, 0xe0702000u, 0x80000506u, 0xbf810000u};

ComputeShaderConfig config(bool int64_atomics) {
    ComputeShaderConfig c;
    c.user_sgprs.resize(16);
    c.local_x = kLanes;
    c.local_y = c.local_z = 1;
    c.storage_buffer_int64_atomics = int64_atomics;
    return c;
}

ShaderResourceTable table(const std::vector<uint8_t>& image, uint32_t tile_mode,
                          const std::vector<uint32_t>& out) {
    ShaderResource buffer{};
    buffer.cls = ResourceClass::ConstantBuffer;
    buffer.binding = 2;
    buffer.sgpr_base = 0;
    buffer.format = DataFormat::Uint32;
    buffer.num_components = 1;
    buffer.stride = 4;
    buffer.gpu_addr = reinterpret_cast<uint64_t>(out.data());
    buffer.size = static_cast<uint32_t>(out.size() * sizeof(uint32_t));
    ShaderResource target{};
    target.cls = ResourceClass::StorageImage;
    target.binding = 5;
    target.sgpr_base = 8;
    target.img_dim = 1;
    target.format = DataFormat::Uint32;
    target.num_components = 2;
    target.width = kWidth;
    target.height = kHeight;
    target.depth = target.declared_mip_levels = 1;
    target.tile_mode = tile_mode;
    target.gpu_addr = reinterpret_cast<uint64_t>(image.data());
    target.size = kWidth * kHeight * 8;
    for (uint32_t c = 0; c < 4; ++c) target.swizzle[c] = 4u + c;
    ShaderResourceTable resources;
    resources.resources = {buffer, target};
    return resources;
}

uint64_t lane_value(uint32_t lane) {
    return uint64_t{7u + (lane & 1u)} << 32u | (100u - lane);
}

// Some texels hold less than either lane's value, some more, some equal in the high word.
uint64_t initial_value(uint32_t x, uint32_t y) {
    constexpr uint64_t values[] = {0, 5, uint64_t{9} << 32u, uint64_t{8} << 32u | 1000u};
    return values[(x + y) % 4];
}

TEST(ImageAtomic64, TheHighWordDecidesAndTheTexelReturnsWhole) {
    for (const uint32_t tile_mode : {0u, 27u}) {
        SCOPED_TRACE(tile_mode);
        std::vector<uint64_t> texels(size_t{kWidth} * kHeight);
        for (uint32_t y = 0; y < kHeight; ++y)
            for (uint32_t x = 0; x < kWidth; ++x)
                texels[size_t{y} * kWidth + x] = initial_value(x, y);
        static std::vector<std::unique_ptr<std::vector<uint8_t>>> alive;   // no address reuse
        const size_t bytes =
            tile_mode ? tiled_surface_bytes(kWidth, kHeight, tile_mode, 0, 8) : texels.size() * 8;
        std::vector<uint8_t>& guest =
            *alive.emplace_back(std::make_unique<std::vector<uint8_t>>(bytes));
        const auto* linear = reinterpret_cast<const uint8_t*>(texels.data());
        if (tile_mode)
            tile_surface(guest.data(), linear, kWidth, kHeight, tile_mode, 0, 8);
        else
            std::memcpy(guest.data(), linear, guest.size());

        std::vector<uint32_t> returned(size_t{2} * kLanes, 0xdeadbeefu);
        const ShaderResourceTable resources = table(guest, tile_mode, returned);
        const ComputeShaderConfig launch = config(true);
        ComputeItem item;
        item.spirv = recompile_compute(kProgram.data(), kProgram.size(), &resources, launch);
        ASSERT_FALSE(item.spirv.empty());
        item.user_sgprs = launch.user_sgprs;
        item.resources = std::make_shared<ShaderResourceTable>(resources);
        item.code_addr = 0x30640000u + tile_mode * 0x100u;
        item.launch.threads_x = item.launch.local_x = kLanes;
        item.launch.threads_y = item.launch.threads_z = 1;
        item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}));

        std::vector<uint64_t> result(texels.size());
        if (tile_mode)
            detile_surface(reinterpret_cast<uint8_t*>(result.data()), guest.data(), kWidth, kHeight,
                           tile_mode, 0, 8);
        else
            std::memcpy(result.data(), guest.data(), guest.size());
        for (uint32_t pair = 0; pair < kLanes / 2; ++pair) {
            const uint32_t x = pair & 15u, y = pair >> 4u, even = 2 * pair, odd = even + 1;
            const uint64_t before = initial_value(x, y);
            texels[size_t{y} * kWidth + x] = std::max({before, lane_value(even), lane_value(odd)});
            const auto got = [&](uint32_t lane) {
                return uint64_t{returned[lane + kLanes]} << 32u | returned[lane];
            };
            const bool even_first =
                got(even) == before && got(odd) == std::max(before, lane_value(even));
            const bool odd_first =
                got(odd) == before && got(even) == std::max(before, lane_value(odd));
            EXPECT_TRUE(even_first || odd_first) << "texel " << x << ", " << y;
        }
        EXPECT_EQ(result, texels);
    }
}

TEST(ImageAtomic64, NeedsTheDeviceFeatureAndBothWords) {
    const std::vector<uint8_t> image(size_t{kWidth} * kHeight * 8);
    const std::vector<uint32_t> out(size_t{2} * kLanes);
    const ShaderResourceTable resources = table(image, 0, out);
    const auto compiles = [&](const std::vector<uint32_t>& words, const ShaderResourceTable& with,
                              bool feature) {
        return !recompile_compute(words.data(), words.size(), &with, config(feature)).empty();
    };
    EXPECT_TRUE(compiles(kProgram, resources, true));
    EXPECT_FALSE(compiles(kProgram, resources, false));
    auto one_word = kProgram;
    one_word[7] = 0xf05c2108u;   // dmask:0x1
    EXPECT_FALSE(compiles(one_word, resources, true));
    auto narrow = resources;
    narrow.resources[1].num_components = 1;
    EXPECT_FALSE(compiles(kProgram, narrow, true)) << "two words into a 32-bit texel";
}

// Lane i stores i + 5 into texel (i & 31, i >> 5), adds 100 to it and loads it, through three
// descriptors, and returns what the last two got.
std::vector<uint32_t> count_and_load_program(bool d16) {
    return {0x3604009fu,
            0x2c060085u,
            0x4a080085u,
            0xf0200108u,
            d16 ? 0x80020402u : 0x00020402u,   // image_store v4, v[2:3], s[8:15]
            0x7e0a02ffu,
            0x00000064u,
            0xf0442108u,
            0x00020502u,   // image_atomic_add v5, v[2:3], s[8:15] glc
            0xbf8c3f70u,
            0xf0000108u,
            0x00020602u,   // image_load v6, v[2:3], s[8:15]
            0xbf8c3f70u,
            0x4a0e00c0u,
            0xe0702000u,
            0x80000500u,
            0xe0702000u,
            0x80000607u,
            0xbf810000u};
}

TEST(ImageAtomic32, LoadsAndStoresOfTheSameImageSeeTheAtomics) {
    constexpr uint32_t width = 24;   // lanes 24..31 and 56..63 are outside
    for (const uint32_t tile_mode : {0u, 27u})
        for (const bool d16 : {false, true}) {
            SCOPED_TRACE(tile_mode + d16);
            static std::vector<std::unique_ptr<std::vector<uint8_t>>> alive;   // no address reuse
            const size_t bytes = tile_mode ? tiled_surface_bytes(width, kHeight, tile_mode, 0, 4)
                                           : size_t{256} * kHeight;
            std::vector<uint8_t>& guest =
                *alive.emplace_back(std::make_unique<std::vector<uint8_t>>(bytes, uint8_t{0x11}));
            std::vector<uint32_t> returned(size_t{2} * kLanes, 0xdeadbeefu);
            ShaderResourceTable resources = table(guest, tile_mode, returned);
            ShaderResource image = resources.resources.back();
            image.width = width;
            image.num_components = 1;
            image.size = width * kHeight * 4;
            image.linear_row_pitch_bytes = tile_mode ? 0 : 256;
            resources.resources.pop_back();
            for (const uint32_t pc : {3u, 7u, 10u}) {
                image.fetch_pc = pc;
                image.binding = 5u + pc;
                resources.resources.push_back(image);
            }
            const ComputeShaderConfig launch = config(false);
            const std::vector<uint32_t> program = count_and_load_program(d16);
            ComputeItem item;
            item.spirv = recompile_compute(program.data(), program.size(), &resources, launch);
            ASSERT_FALSE(item.spirv.empty());
            item.user_sgprs = launch.user_sgprs;
            item.resources = std::make_shared<ShaderResourceTable>(resources);
            item.code_addr = 0x30650000u + tile_mode * 0x100u + d16;
            item.launch.threads_x = item.launch.local_x = kLanes;
            item.launch.threads_y = item.launch.threads_z = 1;
            item.launch.local_y = item.launch.local_z = 1;
            item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
            ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}));

            std::vector<uint32_t> texels(size_t{width} * kHeight);
            if (tile_mode)
                detile_surface(reinterpret_cast<uint8_t*>(texels.data()), guest.data(), width,
                               kHeight, tile_mode, 0, 4);
            else
                for (uint32_t y = 0; y < kHeight; ++y)
                    std::memcpy(&texels[size_t{y} * width], guest.data() + size_t{y} * 256,
                                size_t{width} * 4);
            for (uint32_t lane = 0; lane < kLanes; ++lane) {
                const uint32_t x = lane & 31u, y = lane >> 5u;
                if (x >= width) {
                    EXPECT_EQ(returned[lane + kLanes], 0u) << lane;
                    continue;
                }
                EXPECT_EQ(returned[lane], lane + 5u) << lane;
                EXPECT_EQ(returned[lane + kLanes], lane + 105u) << lane;
                EXPECT_EQ(texels[size_t{y} * width + x], lane + 105u) << lane;
            }
        }
}

// Lane i ORs 1 << (i & 31) into texel (i & 3, (i >> 2) & 1, i >> 3) and stores what it got back.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization): runs before main, single-threaded
const std::vector<uint32_t> kVolumeProgram = {
    0x36040083u, 0xd5480003u, 0x02050500u, 0x2c080083u, 0xd51a0005u,
    0x00010300u, 0xf0642110u, 0x00020502u,   // image_atomic_or v5, v[2:4], s[8:15] dmask:0x1 3D glc
    0xbf8c3f70u, 0xe0702000u, 0x80000500u, 0xbf810000u};

// Lane i swaps 1 << (i & 31) into the same texel if that holds i & ~1.
std::vector<uint32_t> compare_swap_program() {
    std::vector<uint32_t> program = kVolumeProgram;
    program[6] = 0xf0402310u;   // image_atomic_cmpswap v[5:6], v[2:4], s[8:15] dmask:0x3 3D glc
    program.insert(program.begin(), 0x360c00c2u);   // v6 = v0 & -2
    return program;
}

void run_volume(bool compare_swap) {
    constexpr uint32_t width = 5, height = 3, depth = 6;   // lanes 48..63 name slices 6 and 7
    const std::vector<uint32_t> program = compare_swap ? compare_swap_program() : kVolumeProgram;
    const auto texel_of = [&](uint32_t lane) {
        return (size_t{lane >> 3u} * height + ((lane >> 2u) & 1u)) * width + (lane & 3u);
    };
    for (const uint32_t tile_mode : {0u, 27u}) {
        SCOPED_TRACE(tile_mode);
        std::vector<uint32_t> texels(size_t{width} * height * depth);
        for (size_t i = 0; i < texels.size(); ++i)
            texels[i] = static_cast<uint32_t>(i * 0x01010101u);
        for (uint32_t lane = 0; compare_swap && lane < 8 * depth; ++lane)
            texels[texel_of(lane)] = lane;
        const size_t linear_bytes = texels.size() * sizeof(uint32_t);
        static std::vector<std::unique_ptr<std::vector<uint8_t>>> alive;   // no address reuse
        std::vector<uint8_t>& guest = *alive.emplace_back(std::make_unique<std::vector<uint8_t>>(
            tile_mode ? tiled_volume_bytes(width, height, depth, tile_mode, 4) : linear_bytes));
        const auto* linear = reinterpret_cast<const uint8_t*>(texels.data());
        if (tile_mode)
            ASSERT_TRUE(tile_volume(guest.data(), guest.size(), linear, width, height, depth,
                                    tile_mode, 4));
        else
            std::memcpy(guest.data(), linear, linear_bytes);

        std::vector<uint32_t> returned(kLanes, 0xdeadbeefu);
        ShaderResourceTable resources = table(guest, tile_mode, returned);
        ShaderResource& target = resources.resources[1];
        target.img_dim = 2;
        target.num_components = 1;
        target.width = width;
        target.height = height;
        target.depth = depth;
        target.size = static_cast<uint32_t>(linear_bytes);
        const ComputeShaderConfig launch = config(false);
        ComputeItem item;
        item.spirv = recompile_compute(program.data(), program.size(), &resources, launch);
        ASSERT_FALSE(item.spirv.empty());
        item.user_sgprs = launch.user_sgprs;
        item.resources = std::make_shared<ShaderResourceTable>(resources);
        item.code_addr = 0x30650000u + tile_mode * 0x100u + (compare_swap ? 0x10000u : 0u);
        item.launch.threads_x = item.launch.local_x = kLanes;
        item.launch.threads_y = item.launch.threads_z = 1;
        item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}));

        for (uint32_t lane = 0; lane < 8 * depth; ++lane) {
            uint32_t& texel = texels[texel_of(lane)];
            EXPECT_EQ(returned[lane], texel) << lane;
            const uint32_t value = 1u << (lane & 31u);
            if (!compare_swap)
                texel |= value;
            else if ((lane & 1u) == 0u)
                texel = value;
        }
        std::vector<uint32_t> result(texels.size());
        if (tile_mode)
            ASSERT_TRUE(detile_volume(reinterpret_cast<uint8_t*>(result.data()), guest.data(),
                                      guest.size(), width, height, depth, tile_mode, 4));
        else
            std::memcpy(result.data(), guest.data(), linear_bytes);
        EXPECT_EQ(result, texels);

        target.declared_mip_levels = 2;   // the levels of a volume chain share their slabs
        EXPECT_TRUE(recompile_compute(program.data(), program.size(), &resources, launch).empty());
    }
}

TEST(ImageAtomicVolume, EverySliceIsReachedAndNothingBeyondTheLast) {
    run_volume(false);
}

TEST(ImageAtomicVolume, ACompareAndSwapWritesOnlyOverWhatItExpects) {
    run_volume(true);
}

}   // namespace
