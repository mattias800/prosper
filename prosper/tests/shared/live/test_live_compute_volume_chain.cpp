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

void write_chain(uint64_t guest, uint32_t depth) {
    for (uint32_t level = 0; level <= kMaxMip; ++level) {
        const TiledVolumeMipLayout layout =
            tiled_volume_mip_layout(kSize, kSize, depth, 4, kTile, kMaxMip, level);
        ASSERT_TRUE(layout.supported);
        std::vector<uint32_t> ids(static_cast<size_t>(layout.allocation_bytes / 4u));
        for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = i;
        const uint32_t size = kSize >> level, slices = std::max(depth >> level, 1u);
        std::vector<uint32_t> where(static_cast<size_t>(size) * size * slices);
        ASSERT_TRUE(detile_volume_mip_level(reinterpret_cast<uint8_t*>(where.data()),
                                            reinterpret_cast<const uint8_t*>(ids.data()),
                                            ids.size() * 4u, size, size, slices, kTile, 4, layout));
        for (uint32_t i = 0; i < where.size(); ++i) {
            const uint32_t colour =
                texel_colour(level, i % size, i / size % size, i / (size * size));
            std::memcpy(reinterpret_cast<uint8_t*>(guest) + static_cast<size_t>(where[i]) * 4u,
                        &colour, 4u);
        }
    }
}

// image_load at (gid, kRow, slice) from the 3D T# in s[0:7], image_store to an RGBA32F row.
ComputeItem load_item(uint64_t source, uint32_t depth, uint32_t slice, const float* output,
                      const uint32_t* indices, const uint32_t* dummy) {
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
    texture.img_dim = 2;
    texture.width = texture.height = kSize;
    texture.depth = depth;
    texture.tile_mode = kTile;
    texture.format = DataFormat::Unorm8;
    texture.num_components = 4;
    texture.declared_mip_levels = kMaxMip + 1;
    texture.mip_chain_element_width = texture.mip_chain_element_height = kSize;
    texture.mip_chain_bytes_per_block = 4;
    texture.mip_chain_max_level = kMaxMip;
    texture.gpu_addr = source;
    texture.size = kSize * kSize * depth * 4u;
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
    const uint32_t code[] = {
        0x7e080300u,   // v4 = gid.x
        0x7e0a0280u + kRow,   // v5 = row
        0x7e0c0280u + slice,   // v6 = slice
        0xf0000f10u,         0x00000004u,   // image_load v[0:3], v[4:6], s[0:7] 3D
        0xbf8c3f70u,   // s_waitcnt
        0x7e0a0280u,   // v5 = 0
        0xf0200f08u,         0x00020004u,   // image_store v[0:3], v[4:5], s[8:15] 2D
        0xbf810000u,
    };
    ComputeItem item;
    item.spirv = recompile_valu(code, std::size(code), 1, 0, &resources);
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

TEST(LiveComputeVolumeChain, LevelZeroComesFromItsPlaceInTheSlab) {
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
        uint32_t depth, slice;
    };
    for (const Arm arm : {Arm{0, 32, 9}, Arm{0x100000, 1, 0}}) {
        SCOPED_TRACE(arm.depth);
        write_chain(guest.base + arm.offset, arm.depth);
        std::fill_n(output, kSize * 4u, -99.0f);
        const ComputeItem item =
            load_item(guest.base + arm.offset, arm.depth, arm.slice, output, indices, dummy);
        ASSERT_FALSE(item.spirv.empty());
        ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}));
        uint32_t wrong = 0;
        for (uint32_t x = 0; x < kSize; ++x)
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t want = (texel_colour(0, x, kRow, arm.slice) >> (8u * c)) & 0xffu;
                wrong += std::lround(output[x * 4u + c] * 255.0f) != static_cast<long>(want);
            }
        EXPECT_EQ(wrong, 0u) << "channels that differ from level zero";
    }
}
