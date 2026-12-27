// A pass that draws to no colour target, for a caller that wants no colour, makes no colour image --
// and still leaves its depth. Kena draws a thousand shadow cube faces a frame this way.
#include "fixtures/render_runner.h"
#include "fixtures/spirv_triangle.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <vector>

namespace {

using prosper::test::BackendDraw;
using prosper::test::FrameResource;
using Site = prosper::test::RenderColorTargetCreateSite;

constexpr uint32_t kSize = 64;
constexpr std::array<float, 4> kBlack{0.0f, 0.0f, 0.0f, 1.0f};

class DepthOnlyPass : public ::testing::Test {
protected:
    void SetUp() override { forget(); }
    void TearDown() override { forget(); }
    static void forget() {
        prosper::test::inject_render_color_target_create_failure_once(Site::None);
        prosper::test::persistent_ds_cache().clear();
    }

    std::vector<uint8_t> triangle(VkCompareOp compare, bool write_depth, bool want_color,
                                  float depth_clear) {
        state_ = {};
        state_.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        state_.color_write_mask = 0xf;
        state_.depth_read_base = state_.depth_write_base = 0x7100000000;
        state_.depth_test_enable = true;
        state_.depth_write_enable = write_depth;
        state_.depth_compare_op = compare;
        state_.depth_clear_value = depth_clear;
        std::vector<BackendDraw> draws(1);
        draws[0].vs.assign(std::begin(kTriVertSpv), std::end(kTriVertSpv));
        draws[0].fs.assign(std::begin(kTriFragSpv), std::end(kTriFragSpv));
        draws[0].vcount = 3;
        draws[0].ps = &state_;
        for (uint32_t set = 0; set < 2; ++set)
            for (const uint32_t binding : {2u, 3u}) {
                FrameResource buffer;
                buffer.set = set;
                buffer.binding = binding;
                draws[0].R.push_back(std::move(buffer));
            }
        return prosper::test::render_draws_rgba(draws, kSize, kSize, nullptr, kBlack.data(), true,
                                                nullptr, nullptr, nullptr, nullptr, nullptr, true,
                                                nullptr, want_color);
    }
    static size_t lit(const std::vector<uint8_t>& pixels) {
        size_t count = 0;
        for (size_t at = 0; at + 4 <= pixels.size(); at += 4)
            count += std::any_of(pixels.begin() + static_cast<std::ptrdiff_t>(at),
                                 pixels.begin() + static_cast<std::ptrdiff_t>(at) + 3,
                                 [](uint8_t channel) { return channel != 0; })
                         ? 1u
                         : 0u;
        return count;
    }
    prosper::gpu::ResolvedPipelineState state_;
};

TEST_F(DepthOnlyPass, MakesNoColourImageAndKeepsItsDepth) {
    const size_t whole = lit(triangle(VK_COMPARE_OP_ALWAYS, false, true, 0.75f));
    ASSERT_GT(whole, 0u);
    forget();
    // Nothing has written depth yet, so nothing is equal to it.
    ASSERT_EQ(lit(triangle(VK_COMPARE_OP_EQUAL, false, true, 0.75f)), 0u);
    forget();

    prosper::test::inject_render_color_target_create_failure_once(Site::Slot0);
    EXPECT_TRUE(triangle(VK_COMPARE_OP_ALWAYS, true, false, 0.75f).empty());
    // The failure is still waiting: no colour image was asked for.
    EXPECT_TRUE(prosper::test::consume_render_color_target_create_failure(Site::Slot0));

    EXPECT_EQ(lit(triangle(VK_COMPARE_OP_EQUAL, false, true, 0.75f)), whole);
}

}   // namespace
