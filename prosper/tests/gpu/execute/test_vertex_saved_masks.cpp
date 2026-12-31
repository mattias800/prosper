// A vertex program that keeps lane masks in the lanes of a VGPR, one half per V_WRITELANE, and
// restores them. Outer Wilds and The Pathless save EXEC around their blend-shape blocks this way.
#include "fixtures/render_runner.h"

#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

using namespace prosper::gpu;

namespace {
// Vertex 1 has x = 4, vertex 2 has y = 4, every other coordinate is -1: with both masks right the
// triangle covers the target. The masks are "vertex 1" and the launch EXEC.
std::vector<uint32_t> vertex_program(uint32_t first_half_lane, uint32_t second_half_lane) {
    return {
        0xd4c20000u, 0x00020081u,   // v_cmp_eq_u32 s[0:1], 1, v0
        0xd7610010u, 0x00010601u,   // v_writelane_b32 v16, s1, 3
        0xd7610010u, 0x00010400u,   // v_writelane_b32 v16, s0, 2
        0xbe800385u, 0xbe810386u,   // s0 = 5; s1 = 6
        0x7d840082u,   // v_cmp_eq_u32 vcc, 2, v0
        0xbe82246au,   // s_and_saveexec_b64 s[2:3], vcc
        0xd7610010u, 0x00010203u,   // v_writelane_b32 v16, s3, 1
        0xd7610010u, 0x00010002u,   // v_writelane_b32 v16, s2, 0
        0xbe820480u,   // s_mov_b64 s[2:3], 0
        0x7e0402f6u,   // v2 = 4.0
        0xd7600002u, 0x00010110u,   // v_readlane_b32 s2, v16, 0
        0xd7600003u, 0x00010310u,   // v_readlane_b32 s3, v16, 1
        0xbefe0402u,   // s_mov_b64 exec, s[2:3]
        0x020404f3u,   // v2 = vcc ? v2 : -1.0
        0xd7600000u, 0x00010110u | first_half_lane << 9,   // v_readlane_b32 s0, v16, lane
        0xd7600001u, 0x00010110u | second_half_lane << 9,   // v_readlane_b32 s1, v16, lane
        0xd5010001u, 0x0001ecf3u,   // v1 = s[0:1] ? 4.0 : -1.0
        0x7e060280u, 0x7e0802f2u,   // v3 = 0; v4 = 1.0
        0xf80008cfu, 0x04030201u,   // exp pos0 v1, v2, v3, v4 done
        0xbf810000u,
    };
}

// Outer Wilds spills EXEC itself, high half first: v1 is 4.0 in the lanes of the EXEC that was
// spilled ("vertex 1"), v2 in those of VCC ("vertex 2").
std::vector<uint32_t> exec_spill_program(uint32_t first_half_lane, uint32_t second_half_lane) {
    return {
        0x7e0202f3u, 0x7e0402f3u,   // v1 = v2 = -1.0
        0xbe84047eu,   // s_mov_b64 s[4:5], exec
        0x7da40081u,   // v_cmpx_eq_u32 1, v0
        0xd7610010u, 0x0001027fu,   // v_writelane_b32 v16, exec_hi, 1
        0xd7610010u, 0x0001007eu,   // v_writelane_b32 v16, exec_lo, 0
        0xbefe0404u,   // s_mov_b64 exec, s[4:5]
        0x7da40082u,   // v_cmpx_eq_u32 2, v0
        0x7e0402f6u,   // v2 = 4.0
        0xd7600000u, 0x00010110u | first_half_lane << 9,   // v_readlane_b32 s0, v16, lane
        0xd7600001u, 0x00010110u | second_half_lane << 9,   // v_readlane_b32 s1, v16, lane
        0xbefe0400u,   // s_mov_b64 exec, s[0:1]
        0x7e0202f6u,   // v1 = 4.0
        0xbefe0404u,   // s_mov_b64 exec, s[4:5]
        0x7e060280u, 0x7e0802f2u,   // v3 = 0; v4 = 1.0
        0xf80008cfu, 0x04030201u,   // exp pos0 v1, v2, v3, v4 done
        0xbf810000u,
    };
}

// VCC ("vertex 1") spilled, another comparison, and VCC reloaded: whole, or its low half only.
std::vector<uint32_t> vcc_reload_program(bool both_halves) {
    std::vector<uint32_t> code{
        0x7d840081u,   // v_cmp_eq_u32 vcc, 1, v0
        0xd7610010u, 0x0001026bu,   // v_writelane_b32 v16, vcc_hi, 1
        0xd7610010u, 0x0001006au,   // v_writelane_b32 v16, vcc_lo, 0
        0x7d840082u,   // v_cmp_eq_u32 vcc, 2, v0
        0x7e0402f3u, 0x7e0602f6u,   // v2 = -1.0; v3 = 4.0
        0x020406f3u,   // v2 = vcc ? v3 : -1.0
        0xd760006au, 0x00010110u,   // v_readlane_b32 vcc_lo, v16, 0
    };
    if (both_halves) code.insert(code.end(), {0xd760006bu, 0x00010310u});   // vcc_hi, v16, 1
    code.insert(code.end(), {
                                0x020206f3u,   // v1 = vcc ? v3 : -1.0
                                0x7e060280u,
                                0x7e0802f2u,   // v3 = 0; v4 = 1.0
                                0xf80008cfu,
                                0x04030201u,   // exp pos0 v1, v2, v3, v4 done
                                0xbf810000u,
                            });
    return code;
}

void expect_a_covered_target(const std::vector<uint32_t>& code) {
    prosper::test::BackendDraw draw;
    draw.vs = recompile_vertex(code.data(), code.size());
    ASSERT_FALSE(draw.vs.empty());
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    // mrt0 = 1, 1, 1, 1
    const uint32_t pixel[] = {0x7e0002f2u, 0xf800080fu, 0x00000000u, 0xbf810000u};
    draw.fs = recompile_fragment(pixel, std::size(pixel));
    ASSERT_FALSE(draw.fs.empty());
    draw.vcount = 3;
    const auto pixels = prosper::test::render_draws_rgba({draw}, 4, 4);
    ASSERT_EQ(pixels.size(), 64u);
    EXPECT_EQ(std::ranges::count(pixels, 255), 64);
}
}   // namespace

TEST(VertexSavedMasks, AMaskSurvivesTheLanesItWasSavedIn) {
    expect_a_covered_target(vertex_program(2, 3));
}

TEST(VertexSavedMasks, ExecSurvivesTheLanesItWasSpilledTo) {
    expect_a_covered_target(exec_spill_program(0, 1));
}

// The two reloads of the last pair change places: first s1, then s0.
std::vector<uint32_t> high_half_first(std::vector<uint32_t> code) {
    const uint32_t low = 0xd7600000u;
    const auto at = std::ranges::find(code, low);
    EXPECT_TRUE(at != code.end() && at[2] == 0xd7600001u);
    std::swap_ranges(at, at + 2, at + 2);
    return code;
}

TEST(VertexSavedMasks, TheHighHalfMayComeFirst) {
    expect_a_covered_target(high_half_first(vertex_program(2, 3)));
    expect_a_covered_target(high_half_first(exec_spill_program(0, 1)));
    // The halves of two masks, and a use of the pair before the low half is there.
    for (const auto& code :
         {high_half_first(vertex_program(2, 1)), high_half_first(vertex_program(0, 3))})
        EXPECT_TRUE(recompile_vertex(code.data(), code.size()).empty());
    auto early = high_half_first(exec_spill_program(0, 1));
    const auto low = std::ranges::find(early, 0xd7600000u);
    std::rotate(low, low + 2, low + 3);   // s_mov_b64 exec, s[0:1] before it
    EXPECT_TRUE(recompile_vertex(early.data(), early.size()).empty());
}

TEST(VertexSavedMasks, AReloadIntoVccEndsTheComparisonThatWasThere) {
    for (const bool both_halves : {false, true}) {
        const auto code = vcc_reload_program(both_halves);
        EXPECT_TRUE(recompile_vertex(code.data(), code.size()).empty()) << both_halves;
    }
}

// The upper half is no mask on its own, and half of one mask does not complete another.
TEST(VertexSavedMasks, HalvesInTheWrongPlaceAreRefused) {
    for (const auto& lanes : {std::pair{3u, 2u}, std::pair{0u, 3u}, std::pair{3u, 3u}}) {
        const auto code = vertex_program(lanes.first, lanes.second);
        EXPECT_TRUE(recompile_vertex(code.data(), code.size()).empty())
            << lanes.first << ", " << lanes.second;
    }
    for (const auto& lanes : {std::pair{1u, 0u}, std::pair{0u, 0u}, std::pair{1u, 1u}}) {
        const auto code = exec_spill_program(lanes.first, lanes.second);
        EXPECT_TRUE(recompile_vertex(code.data(), code.size()).empty())
            << "EXEC " << lanes.first << ", " << lanes.second;
    }
}
