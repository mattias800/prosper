// One guest depth surface attached at two extents (tests/fixtures/persistent_ds_carry.h).
//
// Super Meat Boy 3D lays down depth through a 2304x1296 viewport and shades into 3840x2160 targets
// with the same depth surface. DB_DEPTH_SIZE_XY is 0 in both passes, so each infers its own extent,
// and the shading pass used to test against an image nothing had been drawn into.
#include "fixtures/render_runner.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/live_renderer.hpp"

#include <cstdint>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace {
using prosper::gpu::DrawItem;
using prosper::test::persistent_ds_cache;

constexpr uint32_t kViewport = 32, kReader = 48, kSurface = 64;

const prosper::test::PersistentDsImage* kept_at(uint64_t base, uint32_t extent) {
    for (const auto& [key, image] : persistent_ds_cache())
        if (key.dw == base && key.w == extent && key.h == extent) return &image;
    return nullptr;
}

class DepthSurfaceTwoExtents : public ::testing::Test {
protected:
    static constexpr uint64_t kMappedBytes = 0x200000;

    void SetUp() override {
        prosper::register_builtin_hle();
        const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory"));
        unmap_ = prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"));
        ASSERT_TRUE(map && unmap_);
        ASSERT_EQ(map(reinterpret_cast<uint64_t>(&guest_), kMappedBytes, 2, 0,
                      reinterpret_cast<uint64_t>("depth-surface-two-extents"), 0),
                  0u);
        const uint32_t vs[]{0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
                            0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
                            0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u};
        const uint32_t red[]{0x7E0002F2u, 0x7E020280u, 0x7E040280u, 0x7E0602F2u,
                             0xF800180Fu, 0x03020100u, 0xBF810000u};
        vs_ = prosper::gpu::recompile_vertex(vs, std::size(vs));
        red_ = prosper::gpu::recompile_fragment(red, std::size(red));
        ASSERT_FALSE(vs_.empty() || red_.empty());
        prosper::frontend::register_live_renderer(".", false);
        // Retained images outlive a test, so every test has a surface of its own.
        static uint64_t surface = 0;
        depth_ = guest_ + 0x10000 * surface++;
        color_ = guest_ + 0x100000;
    }
    void TearDown() override { unmap_(guest_, kMappedBytes, 0, 0, 0, 0); }

    // A full-viewport triangle at depth `z`, nearer being greater, through the small viewport.
    DrawItem draw(float z) const {
        DrawItem item;
        item.vs = vs_;
        item.fs = red_;
        item.vertex_count = 3;
        item.ps.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        item.ps.depth_test_enable = true;
        item.ps.depth_compare_op = VK_COMPARE_OP_GREATER_OR_EQUAL;
        item.ps.depth_read_base = item.ps.depth_write_base = depth_;
        item.ps.db_depth_size_xy = size_xy_;
        item.ps.has_viewport = true;
        item.ps.viewport_w = item.ps.viewport_h = float(kViewport);
        item.ps.min_depth = item.ps.max_depth = z;
        return item;
    }
    void lay_down_depth(float z, uint32_t leftover_color = 16) {
        DrawItem item = draw(z);
        item.ps.depth_write_enable = true;
        item.ps.color_write_mask = 0;
        // A leftover colour target, as small as the one Unreal leaves bound.
        item.color0_base = guest_ + 0x180000;
        item.color0_width = item.color0_height = leftover_color;
        (void)prosper::gpu::render_submit_items({item}, kSurface, kSurface);
    }
    // Shades into the whole-size colour target and says whether the pixel at (4, 4) came out red.
    bool shade(float z) {
        DrawItem item = draw(z);
        item.ps.color_write_mask = 0xf;
        item.color0_base = color_;
        item.color0_width = item.color0_height = kSurface;
        (void)prosper::gpu::render_submit_items({item}, kSurface, kSurface);
        prosper::gpu::LiveTargetSnapshot target;
        EXPECT_TRUE(prosper::gpu::read_live_render_target(color_, target) && target.pixels);
        if (!target.pixels) return false;
        const size_t at = (4 * size_t{kSurface} + 4) * 4;
        return (*target.pixels)[at] == 255 && (*target.pixels)[at + 1] == 0;
    }
    std::vector<float> depth_at(uint32_t extent) const {
        std::vector<float> values;
        std::string error;
        for (auto& [key, image] : persistent_ds_cache())
            if (key.dw == depth_ && key.w == extent)
                EXPECT_TRUE(prosper::test::read_persistent_ds_depth(
                    image, extent, extent, VK_IMAGE_ASPECT_DEPTH_BIT, values, error))
                    << error;
        return values;
    }

    static uint32_t size(uint32_t extent) { return (extent - 1) | (extent - 1) << 16; }

    uint64_t guest_ = 0, depth_ = 0, color_ = 0;
    uint32_t size_xy_ = 0;   // DB_DEPTH_SIZE_XY of the draws
    std::vector<uint32_t> vs_, red_;
    prosper::HleFn unmap_ = nullptr;
};
}   // namespace

TEST_F(DepthSurfaceTwoExtents, ALargerPassTestsAgainstWhatTheSmallerOneDrew) {
    lay_down_depth(0.75f);
    ASSERT_TRUE(kept_at(depth_, kViewport));
    EXPECT_FALSE(shade(0.25f)) << "a draw behind the depth pass covered it";
    EXPECT_TRUE(shade(0.875f)) << "a draw in front of it still shows";

    const std::vector<float> depth = depth_at(kSurface);
    ASSERT_EQ(depth.size(), size_t{kSurface} * kSurface);
    EXPECT_EQ(depth[4 * kSurface + 4], 0.75f);
    EXPECT_EQ(depth[40 * kSurface + 40], 0.0f) << "outside the smaller image: the clear value";
}

// The guest programs the surface's size: the depth pass takes it, the colour pass its target's.
TEST_F(DepthSurfaceTwoExtents, ASurfaceOfAProgrammedSizeIsOneSurfaceToo) {
    size_xy_ = size(kReader);
    lay_down_depth(0.75f);
    ASSERT_TRUE(kept_at(depth_, kReader));
    EXPECT_FALSE(shade(0.25f)) << "a draw behind the depth pass covered it";
    EXPECT_TRUE(shade(0.875f));
}

// Two programmed sizes at one address are memory used twice.
TEST_F(DepthSurfaceTwoExtents, AnotherProgrammedSizeIsAnotherSurface) {
    size_xy_ = size(kReader);
    lay_down_depth(0.75f);
    size_xy_ = size(kSurface);
    EXPECT_TRUE(shade(0.25f));
}

// The register holds level zero's size, and the view names the level.
TEST(DepthLevelSize, IsTheSizeOfTheLevelTheViewNames) {
    using prosper::gpu::depth_level_size_xy;
    const uint32_t size = 2047u | 1023u << 16u;
    EXPECT_EQ(depth_level_size_xy(size, 0), size);
    EXPECT_EQ(depth_level_size_xy(size, 0x7ffu), size) << "slices are no level";
    EXPECT_EQ(depth_level_size_xy(size, 1u << 26u), 1023u | 511u << 16u);
    EXPECT_EQ(depth_level_size_xy(size, 11u << 26u), 0u) << "2048x1024 ends in 1x1";
    EXPECT_EQ(depth_level_size_xy(0, 1u << 26u), 0u);
}

TEST_F(DepthSurfaceTwoExtents, ADepthPassWritesIntoTheSurfaceItIsPartOf) {
    lay_down_depth(0.75f);
    ASSERT_FALSE(shade(0.25f));
    const auto* small = kept_at(depth_, kViewport);
    const auto* whole = kept_at(depth_, kSurface);
    ASSERT_TRUE(small && whole);
    const uint64_t before = small->last_depth_write;
    lay_down_depth(0.875f);
    EXPECT_EQ(small->last_depth_write, before) << "the viewport is no surface of its own any more";
    EXPECT_GT(whole->last_depth_write, before);
    EXPECT_FALSE(shade(0.8125f));
}

// Memory shared by two surfaces: something reads one of them at exactly the viewport's extent.
TEST_F(DepthSurfaceTwoExtents, ASurfaceReadAtTheViewportsExtentKeepsIt) {
    lay_down_depth(0.75f);
    ASSERT_FALSE(shade(0.25f));
    (void)prosper::test::find_persistent_ds_sampled(depth_, kViewport, kViewport);
    const auto* small = kept_at(depth_, kViewport);
    ASSERT_TRUE(small);
    const uint64_t before = small->last_depth_write;
    lay_down_depth(0.875f);
    EXPECT_GT(small->last_depth_write, before);
    EXPECT_FALSE(shade(0.8125f)) << "and the larger image still takes it over";
}

// A shadow atlas: the colour target left bound is larger than the viewport and has nothing to do
// with the surface, which a shader then reads at its own extent.
TEST_F(DepthSurfaceTwoExtents, AReadersExtentBeatsALeftoverColourTargets) {
    lay_down_depth(0.75f, kSurface);
    ASSERT_TRUE(kept_at(depth_, kSurface)) << "with nothing else to go by";
    EXPECT_FALSE(prosper::test::find_persistent_ds_sampled(depth_, kReader, kReader).image);
    lay_down_depth(0.875f, kSurface);
    const auto read = prosper::test::find_persistent_ds_sampled(depth_, kReader, kReader);
    ASSERT_TRUE(read.image);
    EXPECT_EQ(depth_at(kReader)[4 * kReader + 4], 0.875f);
}
