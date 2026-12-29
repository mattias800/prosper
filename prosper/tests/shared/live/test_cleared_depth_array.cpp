// A shadow map array that the game cleared but has not drawn: the texels are in its HTILE, not at its
// base (Resident Evil Requiem, Onimusha: Way of the Sword).
#include "fixtures/render_runner.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "host/image/exec_image.hpp"
#include "shared/live/cleared_depth_array.hpp"
#include "shared/live/live_renderer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>

using namespace prosper::gpu;

namespace {
constexpr uint32_t kSide = 256, kLayers = 4, kZx = 24;
constexpr size_t kPlane = 0x40000;   // before the HTILE plane of the array
using Colour = std::array<uint8_t, 4>;
constexpr Colour kCleared{0, 0, 0, 255}, kBase{255, 0, 0, 255};

uint8_t* guest_memory(size_t bytes) {
    static const bool ready = [] {
        prosper::register_builtin_hle();
        prosper::install_trap_handler();
        return true;
    }();
    (void)ready;
    const auto allocate = prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
    const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
    uint64_t guest = 0, physical = 0;
    if (!allocate || !map ||
        allocate(0, 0x200000000ull, bytes, 0x10000, 0, reinterpret_cast<uint64_t>(&physical)) ||
        map(reinterpret_cast<uint64_t>(&guest), bytes, 3, 0, physical, 0x10000))
        return nullptr;
    return reinterpret_cast<uint8_t*>(guest);
}

class ClearedDepthArray : public testing::Test {
protected:
    void SetUp() override {
        ASSERT_NE(memory_, nullptr);
        prosper::frontend::register_live_renderer("", false);
        array_.cls = ResourceClass::Texture;
        array_.binding = 4;
        array_.sgpr_base = 8;
        array_.img_dim = 5;
        array_.width = array_.height = kSide;
        array_.depth = kLayers;
        array_.format = DataFormat::Float32;
        array_.num_components = 1;
        array_.tile_mode = kZx;
        array_.layer_stride_bytes = size_t{kSide} * kSide * 4;
        array_.size = kLayers * kSide * kSide * 4;
        array_.gpu_addr = reinterpret_cast<uint64_t>(memory_ + kPlane);
        array_.metadata_addr = reinterpret_cast<uint64_t>(memory_);
        array_.compression_enabled = true;
        array_.meta_pipe_aligned = true;
        array_.mag_filter = array_.min_filter = 0;
        for (uint32_t c = 0; c < 4; ++c) array_.swizzle[c] = 4 + c;
        metadata_ = gfx10_htile_metadata_bytes(kSide, kSide, kLayers, kZx, true);
        ASSERT_EQ(metadata_, size_t{kLayers} * 0x8000);
        // The base holds 1.0 everywhere.
        std::fill_n(reinterpret_cast<uint32_t*>(memory_ + kPlane), array_.size / 4, 0x3f800000u);
        std::memset(memory_, 0, metadata_);
    }
    // What a draw samples from the middle of a layer.
    Colour drawn(float layer) const {
        ShaderResourceTable table;
        table.resources = {array_};
        const uint32_t vertex[]{0x36020081u, 0x2c040081u, 0x7e020d01u, 0x7e040d02u, 0x7e0a02f6u,
                                0x7e0c02f2u, 0x10020b01u, 0x08020d01u, 0x10040b02u, 0x08040d02u,
                                0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u};
        // v0, v1 = 0.5; v2 = layer; image_sample v[0:3], v[0:2], s[8:15] 2D_ARRAY; export.
        const uint32_t fragment[]{0x7e0002f0u, 0x7e0202f0u, 0x7e0402ffu,
                                  std::bit_cast<uint32_t>(layer), 0xf0800f28u, 0x00820000u,
                                  0xf800080fu, 0x03020100u, 0xbf810000u};
        DrawItem item;
        item.vs = recompile_vertex(vertex, std::size(vertex));
        item.fs = recompile_fragment(fragment, std::size(fragment), &table);
        EXPECT_FALSE(item.vs.empty() || item.fs.empty());
        item.prt = std::make_shared<ShaderResourceTable>(table);
        item.vertex_count = 3;
        item.ps.topology = 3;
        item.ps.color_write_mask = 0xf;
        item.color0_base = 0x35071000;
        const auto image = render_submit_items({item}, 16, 16);
        Colour colour{1, 2, 3, 4};
        if (image.size() == size_t{16} * 16 * 4)
            std::memcpy(colour.data(), &image[(size_t{8} * 16 + 8) * 4], 4);
        return colour;
    }

    uint8_t* memory_ = guest_memory(0x200000);   // lives as long as the test
    ShaderResource array_{};
    size_t metadata_ = 0;
};
}   // namespace

TEST_F(ClearedDepthArray, ReadsZeroInEveryLayer) {
    for (uint32_t layer = 0; layer < kLayers; ++layer)
        EXPECT_EQ(drawn(static_cast<float>(layer)), kCleared) << layer;
}

// The clear is over once one tile of one layer is something else. That is not decoded, and neither the
// old zeros nor the bytes at the base may stand in for it.
TEST_F(ClearedDepthArray, AWriteToThePlaneEndsTheClear) {
    ASSERT_EQ(drawn(0), kCleared);
    ASSERT_EQ(drawn(0), kCleared);
    memory_[metadata_ - 1] = 0xff;
    array_.binding = 5;   // nothing drawn before may answer for this one
    const Colour colour = drawn(0);
    EXPECT_NE(colour, kBase);
    EXPECT_FALSE(prosper::frontend::depth_array_is_cleared(array_));
    memory_[metadata_ - 1] = 0;
    EXPECT_TRUE(prosper::frontend::depth_array_is_cleared(array_));
    EXPECT_EQ(drawn(0), kCleared);
}

TEST_F(ClearedDepthArray, OnlyADepthPlaneIsReadThisWay) {
    EXPECT_TRUE(prosper::frontend::depth_array_is_cleared(array_));
    ShaderResource other = array_;
    other.format = DataFormat::Unorm8;
    EXPECT_FALSE(prosper::frontend::depth_array_is_cleared(other));
    other = array_;
    other.tile_mode = 27;
    EXPECT_FALSE(prosper::frontend::depth_array_is_cleared(other));
    other = array_;
    other.compression_enabled = false;
    EXPECT_FALSE(prosper::frontend::depth_array_is_cleared(other));
}

// Requiem lights its title screen with 32 shadow maps of which it draws a few: each layer's HTILE
// speaks for that layer alone, "not compressed" in one and "cleared" in the next.
TEST_F(ClearedDepthArray, EachLayerIsWhatItsOwnHtileSays) {
    const uint32_t plain = 0x0004000fu;
    for (size_t at = 0; at < metadata_ / kLayers; at += 4) std::memcpy(memory_ + at, &plain, 4);
    EXPECT_FALSE(prosper::frontend::depth_array_is_cleared(array_));
    EXPECT_EQ(drawn(0), kBase);
    for (uint32_t layer = 1; layer < kLayers; ++layer)
        EXPECT_EQ(drawn(static_cast<float>(layer)), kCleared) << layer;
}
