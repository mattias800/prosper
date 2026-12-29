// A strip whose indices contain the restart value is several strips. Onimusha (RE Engine) draws every
// line of text as one strip with a cut after each letter.
#include "gpu/execute/draw_index_source.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include "fixtures/render_runner.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <iterator>
#include <vector>

namespace {

using prosper::gpu::kStripCutIndex;
using prosper::gpu::mark_strip_cuts;
using prosper::gpu::NggIndexRestart;

constexpr uint32_t kWidth = 64, kHeight = 64;

// Vertex n is at x = (n & 3) / 2 - 1, y = (n >> 2) * 2 - 1.
std::vector<uint32_t> grid_vertex() {
    const uint32_t code[] = {
        0x36020083u, 0x2c040082u, 0x7e020d01u, 0x7e040d02u, 0x100602f0u, 0x100804f4u, 0x060606f3u,
        0x060808f3u, 0x7e0e0280u, 0x7e1002f2u, 0xf80008cfu, 0x08070403u, 0xbf810000u,
    };
    return prosper::gpu::recompile_vertex(code, std::size(code));
}

std::vector<uint32_t> white() {
    const uint32_t code[] = {0x7e0002f2u, 0xf800180fu, 0x00000000u, 0xbf810000u};
    return prosper::gpu::recompile_fragment(code, std::size(code));
}

}   // namespace

TEST(StripCut, OnlyTheRestartValueIsMarked) {
    std::vector<uint32_t> narrow = {0, 1, 4, 0xffff, 2, 3, 7};
    EXPECT_EQ(mark_strip_cuts(narrow, NggIndexRestart{true, 0xffffffffu}, 2), 7u)
        << "a 16-bit index is compared with the low half, and a cut is no vertex";
    EXPECT_EQ(narrow, (std::vector<uint32_t>{0, 1, 4, kStripCutIndex, 2, 3, 7}));
    std::vector<uint32_t> wide = {0, 0xffff, 5};
    EXPECT_EQ(mark_strip_cuts(wide, NggIndexRestart{true, 5}, 4), 0xffffu);
    EXPECT_EQ(wide, (std::vector<uint32_t>{0, 0xffff, kStripCutIndex}));
}

TEST(StripCut, NothingIsDrawnBetweenTwoStrips) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    for (const uint32_t topology : {4u, 5u}) {
        ASSERT_TRUE(prosper::gpu::topology_has_strip_cuts(topology));
        prosper::gpu::ResolvedPipelineState state{};
        state.topology = topology;
        state.color_write_mask = 0xf;
        prosper::test::BackendDraw draw;
        draw.vs = grid_vertex();
        draw.fs = white();
        draw.ps = &state;
        draw.indices = {0, 1, 4, kStripCutIndex, 2, 3, 7};
        draw.vcount = 8;
        const std::vector<uint8_t> pixels =
            prosper::test::render_draws_rgba({draw}, kWidth, kHeight);
        ASSERT_EQ(pixels.size(), size_t{kWidth} * kHeight * 4);
        const auto red_at = [&](float x, float y) {
            const auto column = static_cast<size_t>((x + 1) / 2 * kWidth);
            const auto row = static_cast<size_t>((y + 1) / 2 * kHeight);
            return pixels[(row * kWidth + column) * 4];
        };
        EXPECT_EQ(red_at(-0.8f, -0.5f), 255) << "the first strip, topology " << topology;
        EXPECT_EQ(red_at(0.3f, -0.5f), 255) << "the second strip, topology " << topology;
        EXPECT_NE(red_at(-0.35f, -0.5f), 255) << "between them, topology " << topology;
    }
}
