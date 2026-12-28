// A dispatch reads and writes a small 3D image that sits in its allocation's shared 64 KiB block.
// Exactly the written texels may change: a store through the plain volume layout lands on other bytes.
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace prosper::gpu;

namespace {

constexpr uint32_t kTile = 9, kRow = 5, kSlice = 3, kAdded = 0x1000;
constexpr size_t kBlock = 0x10000, kGuestBytes = 0x40000;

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

struct Level {
    uint32_t width, height, depth, max_mip, mip;
};

// texel(gid, kRow, kSlice) += kAdded, on the 3D T# in s[0:7].
ComputeItem add_item(const Level& level, uint64_t image, const uint32_t* indices) {
    ShaderResourceTable resources;
    for (uint32_t binding = 0; binding < 4; ++binding) {
        ShaderResource buffer{};
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.binding = binding;
        buffer.gpu_addr = reinterpret_cast<uint64_t>(indices);
        buffer.size = 64u * 4u;
        resources.resources.push_back(buffer);
    }
    const TiledVolumeTailLayout place = tiled_volume_tail_layout(
        level.width, level.height, level.depth, 4, kTile, level.max_mip, level.mip);
    ShaderResource storage{};
    storage.cls = ResourceClass::StorageImage;
    storage.binding = 4;
    storage.sgpr_base = 0;
    storage.img_dim = 2;
    storage.width = level.width >> level.mip;
    storage.height = level.height >> level.mip;
    storage.depth = level.depth >> level.mip;
    storage.tile_mode = kTile;
    storage.format = DataFormat::Uint32;
    storage.num_components = 1;
    storage.in_mip_tail = place.supported;
    storage.mip_tail_bytes = place.tail_block_bytes;
    storage.mip_tail_x = place.tail_x;
    storage.mip_tail_y = place.tail_y;
    storage.gpu_addr = image;
    storage.size = kBlock;
    resources.resources.push_back(storage);
    for (ShaderResource& r : resources.resources)
        for (uint32_t c = 0; c < 4; ++c) r.swizzle[c] = 4 + c;
    const uint32_t code[] = {
        0x7e020280u + kRow,   // v1 = kRow
        0x7e040280u + kSlice,   // v2 = kSlice
        0xf0003110u,          0x00000300u,   // image_load v3, v[0:2], s[0:7] 3D
        0xbf8c3f70u,   // s_waitcnt
        0x4a0606ffu,          kAdded,   // v3 += kAdded
        0xf0203110u,          0x00000300u,   // image_store v3, v[0:2], s[0:7] 3D
        0xbf810000u,
    };
    ComputeItem item;
    item.spirv = recompile_valu(code, std::size(code), 1, 0, &resources);
    item.resources = std::make_shared<ShaderResourceTable>(resources);
    item.launch.threads_x = storage.width;
    item.launch.local_x = 64;
    item.launch.groups_x = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_y = item.launch.groups_z = 1;
    item.code_addr = 0x4048928100;
    return item;
}

}   // namespace

TEST(LiveComputeVolumeTailStore, OnlyTheWrittenTexelsOfTheSharedBlockChange) {
    prosper::register_builtin_hle();
    const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory"));
    ASSERT_TRUE(map);
    GuestMapping guest;
    ASSERT_EQ(map(reinterpret_cast<uint64_t>(&guest.base), kGuestBytes, 2, 0,
                  reinterpret_cast<uint64_t>("live-compute-volume-tail"), 0),
              0u);
    ASSERT_NE(guest.base, 0u);
    auto* indices = reinterpret_cast<uint32_t*>(guest.base + 0x30000);
    for (uint32_t i = 0; i < 64; ++i) indices[i] = i;

    uint64_t image = guest.base;
    // The whole image is one level; and level one of a chain, whose neighbours must survive.
    for (const Level level : {Level{10, 6, 9, 0, 0}, Level{16, 16, 16, 4, 1}}) {
        SCOPED_TRACE(testing::Message() << level.width << " wide, level " << level.mip);
        const uint32_t width = level.width >> level.mip, height = level.height >> level.mip,
                       depth = level.depth >> level.mip;
        const TiledVolumeTailLayout place = tiled_volume_tail_layout(
            level.width, level.height, level.depth, 4, kTile, level.max_mip, level.mip);
        ASSERT_TRUE(place.supported);
        ASSERT_TRUE(place.tail_x || place.tail_y) << "the plain layout would pass";
        std::vector<uint32_t> before(kBlock / 4);
        for (uint32_t i = 0; i < before.size(); ++i) before[i] = i;   // each word names its place
        std::memcpy(reinterpret_cast<void*>(image), before.data(), kBlock);
        std::vector<uint32_t> where(size_t{width} * height * depth);
        ASSERT_TRUE(detile_volume_tail_level(reinterpret_cast<uint8_t*>(where.data()),
                                             reinterpret_cast<const uint8_t*>(before.data()),
                                             kBlock, width, height, depth, kTile, 4, place.tail_x,
                                             place.tail_y));
        std::vector<uint32_t> want = before;
        for (uint32_t x = 0; x < width; ++x)
            want[where[(size_t{kSlice} * height + kRow) * width + x]] += kAdded;

        const ComputeItem item = add_item(level, image, indices);
        ASSERT_FALSE(item.spirv.empty());
        ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}));
        std::vector<uint32_t> after(before.size());
        std::memcpy(after.data(), reinterpret_cast<const void*>(image), kBlock);
        uint32_t wrong = 0;
        for (size_t i = 0; i < after.size(); ++i) wrong += after[i] != want[i];
        EXPECT_EQ(wrong, 0u) << "words of the block that differ";
        image += kBlock;
    }
}
