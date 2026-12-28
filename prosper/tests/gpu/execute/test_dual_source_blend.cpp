// A SRC1 blend factor reads the pixel program's second export (MRT1) as a second colour of the same
// target. Such a module must say so (Location 0, Index 1), or Vulkan leaves the result undefined.
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/spirv_dual_source.hpp"

#include "fixtures/render_runner.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kWidth = 16, kHeight = 16;
constexpr uint32_t kZero = 0, kOne = 1, kSrc1Color = 15, kOneMinusSrc1Alpha = 18;

// A triangle over the whole target.
std::vector<uint32_t> whole_target() {
    const uint32_t code[] = {
        0x36020081u, 0x2c040081u, 0x7e020d01u, 0x7e040d02u,   // x = id & 1, y = id >> 1
        0x100602f6u, 0x100804f6u, 0x060606f3u, 0x060808f3u,   // times 4, minus 1
        0x7e0e0280u, 0x7e1002f2u, 0xf80008cfu, 0x08070403u, 0xbf810000u,
    };
    return prosper::gpu::recompile_vertex(code, std::size(code));
}

// v0..3 and v4..7 go to MRT0 and MRT1, as inline constants.
std::vector<uint32_t> two_colors(const std::array<uint32_t, 4>& first,
                                 const std::array<uint32_t, 4>& second) {
    std::vector<uint32_t> code;
    code.reserve(13);
    for (uint32_t i = 0; i < 8; ++i)
        code.push_back(0x7e000200u | i << 17u | (i < 4 ? first[i] : second[i - 4]));
    code.insert(code.end(), {0xf800000fu, 0x03020100u, 0xf800181fu, 0x07060504u, 0xbf810000u});
    return prosper::gpu::recompile_fragment(code.data(), code.size());
}

constexpr uint32_t k0 = 128u, kHalf = 240u, k1 = 242u;   // inline 0, 0.5, 1.0

std::vector<std::pair<uint32_t, uint32_t>> decorated(const std::vector<uint32_t>& spirv,
                                                     uint32_t decoration) {
    std::vector<std::pair<uint32_t, uint32_t>> found;
    for (size_t at = 5; at < spirv.size(); at += spirv[at] >> 16u)
        if ((spirv[at] & 0xffffu) == 71u && spirv[at + 2] == decoration)
            found.emplace_back(spirv[at + 1], spirv[at + 3]);
    return found;
}

}   // namespace

TEST(DualSourceBlend, TheSecondOutputBecomesTheSecondColorOfTheFirst) {
    const std::vector<uint32_t> ordinary = two_colors({k1, k0, k0, k1}, {k0, kHalf, k0, k0});
    ASSERT_FALSE(ordinary.empty());
    const auto before = decorated(ordinary, 30u);
    ASSERT_EQ(before.size(), 2u) << "control: two outputs, at locations 0 and 1";
    const std::vector<uint32_t> dual = prosper::gpu::with_dual_source_output(ordinary);
    const auto locations = decorated(dual, 30u);
    ASSERT_EQ(locations.size(), 2u);
    EXPECT_EQ(locations[0].second, 0u);
    EXPECT_EQ(locations[1].second, 0u);
    const auto indexes = decorated(dual, 32u);
    ASSERT_EQ(indexes.size(), 1u);
    EXPECT_EQ(indexes[0].second, 1u);
    for (const auto& [id, location] : before) EXPECT_EQ(id == indexes[0].first, location == 1u);
    EXPECT_EQ(prosper::gpu::with_dual_source_output(dual), dual);
    EXPECT_EQ(prosper::gpu::with_dual_source_output({1, 2}), (std::vector<uint32_t>{1, 2}));
}

TEST(DualSourceBlend, OnlyTheFourSecondColorFactorsAsk) {
    for (uint32_t factor = 0; factor < 20; ++factor)
        EXPECT_EQ(prosper::gpu::blend_factor_reads_second_color(factor),
                  factor >= kSrc1Color && factor <= kOneMinusSrc1Alpha)
            << factor;
}

TEST(DualSourceBlend, BlendsBothColorsIntoOneTarget) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    const std::vector<uint32_t> vertex = whole_target();
    prosper::gpu::ResolvedPipelineState plain{};
    plain.topology = 3;
    plain.color_write_mask = 0xf;
    prosper::gpu::ResolvedPipelineState blended = plain;
    blended.blend_enable = true;
    blended.src_color_blend_factor = kOne;
    blended.dst_color_blend_factor = kSrc1Color;
    blended.src_alpha_blend_factor = kZero;
    blended.dst_alpha_blend_factor = kOneMinusSrc1Alpha;
    // A target bound to slot 1 is not written: the second export is no colour of its own.
    for (prosper::gpu::ResolvedPipelineState* state : {&plain, &blended}) {
        state->color1_write_mask = state->color_targets[1].write_mask = 0xf;
        state->color1_format = state->color_targets[1].format = VK_FORMAT_R8G8B8A8_UNORM;
    }
    prosper::test::BackendDraw below, above;
    below.vs = above.vs = vertex;
    below.vcount = above.vcount = 3;
    below.ps = &plain;
    below.fs = two_colors({k1, k1, k1, k1}, {k1, k1, k0, k1});   // white; yellow in slot 1
    above.ps = &blended;
    above.fs = two_colors({k0, k0, kHalf, k0}, {kHalf, k0, k0, kHalf});
    prosper::test::BackendMrtOutputs out;
    out.color_count = 2;
    const std::vector<uint8_t> pixels =
        prosper::test::render_draws_rgba({below, above}, kWidth, kHeight, nullptr, nullptr, false,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, true, &out);
    ASSERT_EQ(pixels.size(), size_t{kWidth} * kHeight * 4);
    const size_t center = (size_t{kHeight / 2} * kWidth + kWidth / 2) * 4;
    EXPECT_NEAR(pixels[center + 0], 128, 1) << "0 + 1 * 0.5";
    EXPECT_NEAR(pixels[center + 1], 0, 1) << "0 + 1 * 0";
    EXPECT_NEAR(pixels[center + 2], 128, 1) << "0.5 + 1 * 0";
    EXPECT_NEAR(pixels[center + 3], 128, 1) << "1 * (1 - 0.5)";
    ASSERT_EQ(out.colors[1].size(), pixels.size());
    EXPECT_EQ(out.colors[1][center + 0], 255) << "as the first draw left it";
    EXPECT_EQ(out.colors[1][center + 1], 255);
    EXPECT_EQ(out.colors[1][center + 2], 0);
}
