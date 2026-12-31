// Live compute reads a 3D texture whose mip levels are interleaved per slab (#5561). Every texel of
// level zero has its own colour, so a read through the plain volume or 2D layout cannot match. The
// one-slice arm is the shape where a depth test alone would pick the 2D reader.
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace prosper::gpu;

namespace {

constexpr uint32_t kSize = 64, kMaxMip = 2, kTile = 5, kRow = 17;
constexpr size_t kGuestBytes = 0x200000;

struct GuestMapping {
    uint64_t base = 0;
    GuestMapping() = default;
    GuestMapping(const GuestMapping&) = delete;
    GuestMapping& operator=(const GuestMapping&) = delete;
    ~GuestMapping() {
        if (!base) return;
        if (auto unmap = prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap")))
            unmap(base, kGuestBytes, 0, 0, 0, 0);
    }
};

uint32_t texel_colour(uint32_t level, uint32_t x, uint32_t y, uint32_t z) {
    return (x * 4u) | (y * 4u) << 8u | (z * 8u) << 16u | (level * 80u + 20u) << 24u;
}

// The texel's bytes: all four channels, or one byte that differs between neighbours on every axis.
uint32_t guest_texel(uint32_t bytes, uint32_t level, uint32_t x, uint32_t y, uint32_t z) {
    return bytes == 4u ? texel_colour(level, x, y, z)
                       : (x * 3u + y * 7u + z * 29u + level * 101u + 5u) & 0xffu;
}

void write_chain(uint64_t guest, uint32_t depth, uint32_t bytes) {
    for (uint32_t level = 0; level <= kMaxMip; ++level) {
        const TiledVolumeMipLayout layout =
            tiled_volume_mip_layout(kSize, kSize, depth, bytes, kTile, kMaxMip, level);
        ASSERT_TRUE(layout.supported);
        const uint32_t size = kSize >> level, slices = std::max(depth >> level, 1u);
        std::vector<uint32_t> where(static_cast<size_t>(size) * size * slices);
        std::vector<uint8_t> ids(static_cast<size_t>(layout.allocation_bytes));
        std::vector<uint8_t> linear(where.size() * bytes);
        // One byte of every texel's index per pass, so that one-byte texels can carry it too.
        for (uint32_t shift = 0; shift < 32u; shift += 8u) {
            for (size_t i = 0; i < ids.size(); i += bytes)
                ids[i] = static_cast<uint8_t>((i / bytes) >> shift);
            ASSERT_TRUE(detile_volume_mip_level(linear.data(), ids.data(), ids.size(), size, size,
                                                slices, kTile, bytes, layout));
            for (size_t i = 0; i < where.size(); ++i)
                where[i] |= uint32_t{linear[i * bytes]} << shift;
        }
        for (uint32_t i = 0; i < where.size(); ++i) {
            const uint32_t texel =
                guest_texel(bytes, level, i % size, i / size % size, i / (size * size));
            std::memcpy(reinterpret_cast<uint8_t*>(guest) + static_cast<size_t>(where[i]) * bytes,
                        &texel, bytes);
        }
    }
}

enum class Read { Sample, Fetch };

// image_sample_l at the centre of texel (gid, kRow, slice) of `level`, or image_load_mip of it, from the 3D T# in s[0:7], image_store to an RGBA32F row.
ComputeItem load_item(Read read, uint64_t source, uint32_t depth, uint32_t slice, uint32_t level,
                      uint32_t bytes, const float* output, const uint32_t* indices,
                      const uint32_t* dummy) {
    ShaderResourceTable resources;
    for (uint32_t binding = 0; binding < 4; ++binding) {
        ShaderResource buffer{};
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.binding = binding;
        buffer.gpu_addr = reinterpret_cast<uint64_t>(binding ? dummy : indices);
        buffer.size = binding ? 16u : kSize * 4u;
        resources.resources.push_back(buffer);
    }
    ShaderResource texture{};
    texture.cls = ResourceClass::Texture;
    texture.binding = 4;
    texture.sgpr_base = 0;
    texture.sampler_sgpr_base = 16;
    texture.max_lod = kMaxMip;
    texture.img_dim = 2;
    texture.width = texture.height = kSize;
    texture.depth = depth;
    texture.tile_mode = kTile;
    texture.format = DataFormat::Unorm8;
    texture.num_components = bytes;
    texture.declared_mip_levels = kMaxMip + 1;
    texture.mip_chain_element_width = texture.mip_chain_element_height = kSize;
    texture.mip_chain_bytes_per_block = bytes;
    texture.mip_chain_max_level = kMaxMip;
    texture.gpu_addr = source;
    texture.size = kSize * kSize * depth * bytes;
    resources.resources.push_back(texture);
    ShaderResource out{};
    out.cls = ResourceClass::StorageImage;
    out.binding = 5;
    out.sgpr_base = 8;
    out.img_dim = 1;
    out.width = kSize;
    out.height = out.depth = 1;
    out.format = DataFormat::Float32;
    out.num_components = 4;
    out.gpu_addr = reinterpret_cast<uint64_t>(output);
    out.size = kSize * 16;
    resources.resources.push_back(out);
    for (ShaderResource& r : resources.resources)
        for (uint32_t c = 0; c < 4; ++c) r.swizzle[c] = 4 + c;
    const auto scale = [](uint32_t texels) {
        return std::bit_cast<uint32_t>(1.0f / static_cast<float>(texels));
    };
    const auto centre = [](uint32_t texel, uint32_t texels) {
        return std::bit_cast<uint32_t>((static_cast<float>(texel) + 0.5f) /
                                       static_cast<float>(texels));
    };
    const uint32_t size = kSize >> level;
    const std::vector<uint32_t> store{
        0xbf8c3f70u,   // s_waitcnt
        0x7e080308u,   // v4 = gid.x
        0x7e0a0280u,   // v5 = 0
        0xf0200f08u, 0x00020004u,   // image_store v[0:3], v[4:5], s[8:15] 2D
        0xbf810000u,
    };
    std::vector<uint32_t> code{
        0x7e100300u,   // v8 = gid.x
        0x7e080d00u,   // v4 = float(gid.x)
        0x060808f0u,   // v4 += 0.5
        0x100808ffu, scale(size),   // v4 *= 1 / size
        0x7e0a02ffu, centre(kRow, size),
        0x7e0c02ffu, centre(slice, std::max(depth >> level, 1u)),
        0x7e0e02ffu, std::bit_cast<uint32_t>(static_cast<float>(level)),
        0xf0900f10u, 0x00800004u,   // image_sample_l v[0:3], v[4:7], s[0:7], s[16:19] 3D
    };
    if (read == Read::Fetch)
        code = {0x7e100300u, 0x7e080300u, 0x7e0a02ffu, kRow, 0x7e0c02ffu,
                slice,       0x7e0e02ffu, level,   // v8 = gid.x, v[4:7] = gid.x, kRow, slice, level
                0xf0040f10u, 0x00000004u};   // image_load_mip v[0:3], v[4:7], s[0:7] 3D
    code.insert(code.end(), store.begin(), store.end());
    ComputeItem item;
    item.spirv = recompile_valu(code.data(), code.size(), 1, 0, &resources);
    item.resources = std::make_shared<ShaderResourceTable>(resources);
    item.launch.threads_x = kSize;
    item.launch.local_x = 64;
    item.launch.groups_x = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_y = item.launch.groups_z = 1;
    item.code_addr = 0x5561;
    return item;
}

}   // namespace

TEST(LiveComputeVolumeChain, EachLevelComesFromItsPlaceInTheSlab) {
    prosper::register_builtin_hle();
    const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory"));
    ASSERT_TRUE(map);
    GuestMapping guest;
    ASSERT_EQ(map(reinterpret_cast<uint64_t>(&guest.base), kGuestBytes, 2, 0,
                  reinterpret_cast<uint64_t>("live-compute-volume-chain"), 0),
              0u);
    ASSERT_NE(guest.base, 0u);
    auto* indices = reinterpret_cast<uint32_t*>(guest.base + 0x1c0000);
    auto* dummy = reinterpret_cast<uint32_t*>(guest.base + 0x1d0000);
    auto* output = reinterpret_cast<float*>(guest.base + 0x1e0000);
    for (uint32_t i = 0; i < kSize; ++i) indices[i] = i;
    std::memset(dummy, 0, 16);

    struct Arm {
        uint64_t offset;
        uint32_t depth, slice, level, bytes;
        Read read = Read::Sample;
    };
    for (const Arm arm : {Arm{0, 32, 9, 0, 4}, Arm{0x100000, 1, 0, 0, 4}, Arm{0, 32, 9, 0, 1},
                          Arm{0, 32, 9, 1, 4}, Arm{0, 32, 9, 1, 1},
                          Arm{0, 32, 9, 0, 4, Read::Fetch}, Arm{0, 32, 9, 1, 4, Read::Fetch}}) {
        SCOPED_TRACE(testing::Message()
                     << arm.depth << " slices, " << arm.bytes << " bytes, level " << arm.level);
        write_chain(guest.base + arm.offset, arm.depth, arm.bytes);
        std::fill_n(output, kSize * 4u, -99.0f);
        const ComputeItem item = load_item(arm.read, guest.base + arm.offset, arm.depth, arm.slice,
                                           arm.level, arm.bytes, output, indices, dummy);
        ASSERT_FALSE(item.spirv.empty());
        ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}));
        uint32_t wrong = 0;
        for (uint32_t x = 0; x < kSize >> arm.level; ++x)
            for (uint32_t c = 0; c < 4; ++c) {
                // A channel the format lacks reads as 0, and alpha as 1.
                const uint32_t want =
                    c < arm.bytes
                        ? (guest_texel(arm.bytes, arm.level, x, kRow, arm.slice) >> (8u * c)) &
                              0xffu
                        : (c == 3 ? 255u : 0u);
                wrong += std::lround(output[x * 4u + c] * 255.0f) != static_cast<long>(want);
            }
        EXPECT_EQ(wrong, 0u) << "channels that differ from the level";
    }
}
