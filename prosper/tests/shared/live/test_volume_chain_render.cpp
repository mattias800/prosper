// A sampled 3D texture with a mip chain (#5561): the live renderer must upload the guest's own
// levels, and each LOD must sample its own level at the right slice.
//
// Every texel of the chain holds a different colour. The sampler's LOD clamp pins one level per draw
// and an 8x8 target point-samples one slice of it, so a wrong level, slice or slab shows as a wrong
// colour. Placement itself is checked against fixed addresses in test_volume_chain_upload; here the
// chain is written through that layout.
#include "fixtures/render_runner.h"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/ir/image_mip_clamp_cases.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "host/image/exec_image.hpp"
#include "shared/live/live_renderer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace prosper::gpu;

namespace {

constexpr uint32_t kWidth = 64, kHeight = 64, kDepth = 32, kMaxMip = 2, kTile = 5, kTarget = 8;
constexpr uint64_t kGuestBytes = 0x200000;
constexpr float kSliceCoordinate = 0.3f;

uint32_t texel_colour(uint32_t level, uint32_t x, uint32_t y, uint32_t z) {
    return (level * 80u + 20u) | (x * 4u) << 8u | (y * 4u) << 16u | (z * 8u) << 24u;
}

class VolumeChainRender : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        prosper::register_builtin_hle();
        prosper::frontend::register_live_renderer(".", false);
    }

    void SetUp() override {
        const auto alloc = prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
        const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
        ASSERT_TRUE(alloc && map);
        ASSERT_EQ(alloc(0, 0x200000000ull, kGuestBytes, 0x10000, 0,
                        reinterpret_cast<uint64_t>(&physical_)),
                  0u);
        ASSERT_EQ(map(reinterpret_cast<uint64_t>(&guest_), kGuestBytes, 2, 0, physical_, 0x10000),
                  0u);
        ASSERT_NE(guest_, 0u);
        for (uint32_t level = 0; level <= kMaxMip; ++level) write_level(level);
        notify_guest_gpu_write(guest_, kGuestBytes);
    }

    void TearDown() override {
        if (!guest_) return;
        prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"))(guest_, kGuestBytes, 0, 0, 0, 0);
        prosper::Hle::lookup(prosper::nid_hash("sceKernelReleaseDirectMemory"))(
            physical_, kGuestBytes, 0, 0, 0, 0);
    }

    void write_level(uint32_t level) const {
        const TiledVolumeMipLayout layout =
            tiled_volume_mip_layout(kWidth, kHeight, kDepth, 4, kTile, kMaxMip, level);
        ASSERT_TRUE(layout.supported);
        std::vector<uint32_t> ids(static_cast<size_t>(layout.allocation_bytes / 4u));
        for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = i;
        const uint32_t w = kWidth >> level, h = kHeight >> level, d = kDepth >> level;
        std::vector<uint32_t> where(static_cast<size_t>(w) * h * d);
        ASSERT_TRUE(detile_volume_mip_level(reinterpret_cast<uint8_t*>(where.data()),
                                            reinterpret_cast<const uint8_t*>(ids.data()),
                                            ids.size() * 4u, w, h, d, kTile, 4, layout));
        for (uint32_t z = 0; z < d; ++z)
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x) {
                    const uint32_t colour = texel_colour(level, x, y, z);
                    std::memcpy(reinterpret_cast<uint8_t*>(guest_) +
                                    static_cast<size_t>(where[(z * h + y) * w + x]) * 4u,
                                &colour, 4u);
                }
    }

    ShaderResource texture(uint32_t levels, uint32_t lod) const {
        ShaderResource r{};
        r.cls = ResourceClass::Texture;
        r.format = DataFormat::Unorm8;
        r.num_components = 4;
        r.binding = 4;
        r.sgpr_base = 8;
        r.img_dim = 2;
        r.width = kWidth;
        r.height = kHeight;
        r.depth = kDepth;
        r.tile_mode = kTile;
        r.declared_mip_levels = levels;
        r.mip_chain_element_width = kWidth;
        r.mip_chain_element_height = kHeight;
        r.mip_chain_bytes_per_block = 4;
        r.mip_chain_max_level = kMaxMip;
        r.mag_filter = r.min_filter = r.mip_filter = 0;   // point sampling
        r.min_lod = r.max_lod = static_cast<float>(lod);
        r.gpu_addr = guest_;
        return r;
    }

    static DrawItem draw(const ShaderResource& resource, uint64_t target) {
        static const uint32_t vs[] = {
            0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
            0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
            0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
        };
        static const uint32_t ps[] = {
            0x100000ffu, std::bit_cast<uint32_t>(1.0f / kTarget),   // v0 = x / 8
            0x100202ffu, std::bit_cast<uint32_t>(1.0f / kTarget),   // v1 = y / 8
            0x7e0402ffu, std::bit_cast<uint32_t>(kSliceCoordinate),   // v2 = slice
            0xf0800f10u, 0x00820000u,   // image_sample, dim 3D
            0xf800000fu, 0x03020100u,
            0xbf810000u,
        };
        auto table = std::make_shared<ShaderResourceTable>();
        table->resources.push_back(resource);
        DrawItem item;
        item.vs = recompile_vertex(vs, std::size(vs));
        const PixelSystemInputMapping positions{0x300u, 0x300u};
        item.fs = recompile_fragment(ps, std::size(ps), table.get(), &positions);
        item.prt = table;
        item.vertex_count = 3;
        item.ps.topology = 3;
        item.ps.color_write_mask = 15;
        item.color0_base = target;
        item.color0_width = item.color0_height = kTarget;
        return item;
    }

    // Largest channel error of the target against the chain's own `level`.
    static int worst_error(const std::vector<uint8_t>& actual, uint32_t level) {
        if (actual.size() != static_cast<size_t>(kTarget) * kTarget * 4u) return 999;
        const uint32_t w = kWidth >> level, h = kHeight >> level, d = kDepth >> level;
        const auto z = static_cast<uint32_t>(kSliceCoordinate * static_cast<float>(d));
        int worst = 0;
        for (uint32_t y = 0; y < kTarget; ++y)
            for (uint32_t x = 0; x < kTarget; ++x) {
                const uint32_t colour = texel_colour(level, (2 * x + 1) * w / (2 * kTarget),
                                                     (2 * y + 1) * h / (2 * kTarget), z);
                for (uint32_t c = 0; c < 4; ++c)
                    worst = std::max(worst, std::abs(int(actual[(y * kTarget + x) * 4 + c]) -
                                                     int((colour >> (8 * c)) & 0xffu)));
            }
        return worst;
    }

    uint64_t guest_ = 0, physical_ = 0;
};

}   // namespace

TEST_F(VolumeChainRender, EachLodSamplesTheGuestsOwnLevel) {
    for (uint32_t level = 0; level <= kMaxMip; ++level) {
        SCOPED_TRACE(level);
        const auto actual = render_submit_items(
            {draw(texture(kMaxMip + 1, level), 0x74000000 + level * 0x10000)}, kTarget, kTarget);
        const auto stats = prosper::test::backend_texture_upload_stats();
        EXPECT_LE(worst_error(actual, level), 1);
        if (level == 0)
            EXPECT_EQ(stats.upload_bytes, (64u * 64u * 32u + 32u * 32u * 16u + 16u * 16u * 8u) * 4u)
                << "all three levels are staged";
        else
            EXPECT_EQ(stats.unique_uploads, 0u) << "an unchanged chain is not uploaded again";
    }
}

// Two views of one address can differ only in their level count, which the decode key does not hold.
TEST_F(VolumeChainRender, AShorterChainIsNotReusedForALongerOne) {
    const auto same_pass = render_submit_items(
        {draw(texture(2, 0), 0x75000000), draw(texture(3, 2), 0x75000000)}, kTarget, kTarget);
    EXPECT_LE(worst_error(same_pass, 2), 1) << "same pass";
    (void)render_submit_items({draw(texture(2, 1), 0x75100000)}, kTarget, kTarget);
    const auto across = render_submit_items({draw(texture(3, 2), 0x75200000)}, kTarget, kTarget);
    EXPECT_LE(worst_error(across, 2), 1) << "across submits";
}

// The cached texture is checked against the whole allocation: a change in its first block, which only
// level 2 uses, and one in its last block, past the end of a volume without mips.
TEST_F(VolumeChainRender, AChangeAnywhereInTheAllocationIsNoticed) {
    (void)render_submit_items({draw(texture(3, 2), 0x76000000)}, kTarget, kTarget);
    std::memset(reinterpret_cast<void*>(guest_), 0x40, 2ull * 4096u);
    notify_guest_gpu_write(guest_, 2ull * 4096u);
    const auto smallest = render_submit_items({draw(texture(3, 2), 0x76000000)}, kTarget, kTarget);
    ASSERT_EQ(smallest.size(), static_cast<size_t>(kTarget) * kTarget * 4u);
    EXPECT_EQ(smallest[0], 0x40);

    constexpr uint64_t kLastBlock = 167ull * 4096u;   // slices 24-31 of level 0
    std::memset(reinterpret_cast<uint8_t*>(guest_) + kLastBlock, 0x50, 4096u);
    notify_guest_gpu_write(guest_ + kLastBlock, 4096u);
    (void)render_submit_items({draw(texture(3, 0), 0x76000000)}, kTarget, kTarget);
    EXPECT_EQ(prosper::test::backend_texture_upload_stats().unique_uploads, 1u)
        << "level zero's last slab belongs to the validated range";
}

// A block-compressed 3D texture. Each slice has its own colour, so a renderer that reads one 2D slice
// of blocks shows black or the first slice.
TEST_F(VolumeChainRender, ABlockCompressedVolumeSamplesTheRightSlice) {
    constexpr uint32_t kBlocks = kWidth / 4, kSlices = 16, kBc4Bytes = 8;
    const size_t slice = size_t{kBlocks} * kBlocks;
    const size_t bytes = tiled_volume_bytes(kBlocks, kBlocks, kSlices, kTile, kBc4Bytes);
    ASSERT_TRUE(bytes && bytes <= kGuestBytes);
    std::vector<uint64_t> ids(bytes / kBc4Bytes);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = i;
    std::vector<uint64_t> where(slice * kSlices);
    ASSERT_TRUE(detile_volume(reinterpret_cast<uint8_t*>(where.data()),
                              reinterpret_cast<const uint8_t*>(ids.data()), bytes, kBlocks, kBlocks,
                              kSlices, kTile, kBc4Bytes));
    for (size_t i = 0; i < where.size(); ++i) {
        const uint64_t red = i / slice * 15u + 10u;   // both endpoints: one colour per block
        const uint64_t block = red | red << 8u;
        std::memcpy(reinterpret_cast<uint8_t*>(guest_) + where[i] * kBc4Bytes, &block, kBc4Bytes);
    }
    notify_guest_gpu_write(guest_, kGuestBytes);

    ShaderResource r = texture(1, 0);
    r.format = DataFormat::Bc4;
    r.num_components = 1;
    r.depth = kSlices;
    r.mip_chain_max_level = 0;
    EXPECT_EQ(gpu_capture_resource_footprint(r), bytes);
    const auto actual = render_submit_items({draw(r, 0x74100000)}, kTarget, kTarget);
    ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
    const auto z = static_cast<int>(kSliceCoordinate * static_cast<float>(kSlices));
    for (size_t i = 0; i < actual.size(); i += 4) ASSERT_NEAR(actual[i], z * 15 + 10, 1) << i;
}

// The guest writes each level of an integer texture itself, and a pixel shader loads a level that it
// computes (Stray's six-level RG16_UINT pyramid). No level can be generated from the one above it.
TEST_F(VolumeChainRender, AnIntegerTexturesOwnLevelsAreLoaded) {
    namespace chain = prosper::test::ir::image_mip_clamp;
    for (const chain::Geometry& geometry : {chain::kAllTail64R32, chain::kNonTail256R32}) {
        const uint32_t levels = geometry.max_mip + 1;
        const std::vector<uint8_t> image = chain::image_bytes(geometry);
        ASSERT_LE(image.size(), kGuestBytes);
        std::memcpy(reinterpret_cast<void*>(guest_), image.data(), image.size());
        notify_guest_gpu_write(guest_, kGuestBytes);
        for (uint32_t level = 0; level < levels; ++level) {
            SCOPED_TRACE(level);
            ShaderResource r = chain::texture(levels, guest_, geometry);
            r.binding = 4;
            r.sgpr_base = 8;
            DrawItem item = draw(r, 0x74200000 + level * 0x10000);
            const uint32_t ps[] = {
                0x7e000280u,           0x7e020280u,
                0x7e040280u + level,   // v0, v1, v2 = 0, 0, level
                0xf0040100u | 1u << 3, 0x00020400u,   // image_load_mip v4, v[0:2], s[8:15] dim:2D
                0x3608088fu,   // v_and_b32 v4, 15, v4: a level's texels hold 0x7100 + level
                0x7e080d04u,   // v_cvt_f32_u32 v4, v4
                0x100808ffu,           std::bit_cast<uint32_t>(20.0f / 255),
                0xf800000fu,           0x04040404u,
                0xbf810000u,
            };
            item.fs = recompile_fragment(ps, std::size(ps), item.prt.get());
            ASSERT_FALSE(item.fs.empty());
            const auto actual = render_submit_items({item}, kTarget, kTarget);
            ASSERT_FALSE(actual.empty());
            EXPECT_EQ(actual[0], level * 20);
        }
    }
}

// A 3D texture's level that the shader computes (Gollum's 64x64x64 R32_UINT shadow page table).
TEST_F(VolumeChainRender, AnIntegerVolumesOwnLevelsAreLoaded) {
    const auto by_255 = std::bit_cast<uint32_t>(1.0f / 255);
    for (uint32_t level = 0; level <= kMaxMip; ++level) {
        SCOPED_TRACE(level);
        ShaderResource r = texture(kMaxMip + 1, 0);
        r.format = DataFormat::Uint32;
        r.num_components = 1;
        DrawItem item = draw(r, 0x74300000 + level * 0x10000);
        const uint32_t ps[] = {
            0x7e000285u, 0x7e020289u, 0x7e040283u, 0x7e060280u + level,   // v[0:3] = 5, 9, 3, level
            0xf0040110u, 0x00020800u,   // image_load_mip v8, v[0:3], s[8:15] dim:3D
            0x7e082308u, 0x7e0a2508u, 0x7e0c2708u, 0x7e0e2908u,   // v4..v7 = float(byte 0..3 of v8)
            0x100808ffu, by_255,      0x100a0affu, by_255,
            0x100c0cffu, by_255,      0x100e0effu, by_255,
            0xf800180fu, 0x07060504u, 0xbf810000u,
        };
        item.fs = recompile_fragment(ps, std::size(ps), item.prt.get());
        ASSERT_FALSE(item.fs.empty());
        const auto actual = render_submit_items({item}, kTarget, kTarget);
        ASSERT_FALSE(actual.empty());
        const uint32_t want = texel_colour(level, 5, 9, 3);
        for (uint32_t c = 0; c < 4; ++c) EXPECT_EQ(actual[c], (want >> (8 * c)) & 0xffu) << c;
    }
}

// The same with a mip chain, whose levels are placed by blocks and share every slab.
TEST_F(VolumeChainRender, ABlockCompressedChainSamplesItsOwnLevels) {
    constexpr uint32_t kBlocks = kWidth / 4, kBc4Bytes = 8;
    const auto red_of = [](uint32_t level, uint32_t z) { return 20u + level * 80u + z * 2u; };
    for (uint32_t level = 0; level <= kMaxMip; ++level) {
        const TiledVolumeMipLayout layout =
            tiled_volume_mip_layout(kBlocks, kBlocks, kDepth, kBc4Bytes, kTile, kMaxMip, level);
        ASSERT_TRUE(layout.supported && layout.allocation_bytes <= kGuestBytes);
        std::vector<uint64_t> ids(layout.allocation_bytes / kBc4Bytes);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = i;
        const uint32_t side = kBlocks >> level, depth = kDepth >> level;
        std::vector<uint64_t> where(size_t{side} * side * depth);
        ASSERT_TRUE(detile_volume_mip_level(
            reinterpret_cast<uint8_t*>(where.data()), reinterpret_cast<const uint8_t*>(ids.data()),
            layout.allocation_bytes, side, side, depth, kTile, kBc4Bytes, layout));
        for (size_t i = 0; i < where.size(); ++i) {
            const uint64_t red = red_of(level, static_cast<uint32_t>(i / (size_t{side} * side)));
            const uint64_t block = red | red << 8u;   // both endpoints: one colour per block
            std::memcpy(reinterpret_cast<uint8_t*>(guest_) + where[i] * kBc4Bytes, &block,
                        kBc4Bytes);
        }
    }
    notify_guest_gpu_write(guest_, kGuestBytes);
    for (uint32_t level = 0; level <= kMaxMip; ++level) {
        ShaderResource r = texture(kMaxMip + 1, level);
        r.format = DataFormat::Bc4;
        r.num_components = 1;
        r.mip_chain_element_width = r.mip_chain_element_height = kBlocks;
        r.mip_chain_bytes_per_block = kBc4Bytes;
        const auto actual =
            render_submit_items({draw(r, 0x74200000 + level * 0x10000)}, kTarget, kTarget);
        ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
        const auto z =
            static_cast<uint32_t>(kSliceCoordinate * static_cast<float>(kDepth >> level));
        for (size_t i = 0; i < actual.size(); i += 4)
            ASSERT_NEAR(actual[i], red_of(level, z), 1) << "level " << level << " pixel " << i / 4;
        if (level)
            EXPECT_EQ(prosper::test::backend_texture_upload_stats().unique_uploads, 0u)
                << "an unchanged chain is neither decoded nor uploaded again";
    }

    std::memset(reinterpret_cast<void*>(guest_), 0x40, 4096u);   // the tail, with the last level
    notify_guest_gpu_write(guest_, 4096u);
    ShaderResource r = texture(kMaxMip + 1, kMaxMip);
    r.format = DataFormat::Bc4;
    r.num_components = 1;
    r.mip_chain_element_width = r.mip_chain_element_height = kBlocks;
    r.mip_chain_bytes_per_block = kBc4Bytes;
    const auto changed = render_submit_items({draw(r, 0x74300000)}, kTarget, kTarget);
    ASSERT_FALSE(changed.empty());
    EXPECT_EQ(changed[0], 0x40);
}
