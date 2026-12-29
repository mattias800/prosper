// S_BITSET0_B64 and S_BITSET1_B64 name one bit of a pair by S0[5:0]. The pair is a number, or the
// lanes of a compare.
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "vector_lane_harness.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace prosper::test::ir;

namespace {
// v2 of each lane, with every lane on. A lane is in the compare below when its v2 is not zero.
LaneInputs lanes_in(uint64_t mask) {
    LaneInputs in = lane_inputs(0x1c1e);
    for (uint32_t lane = 0; lane < in.lanes(); ++lane) {
        in.s0[lane] = static_cast<uint32_t>((mask >> lane) & 1u) * (lane + 1u);
        in.active[lane] = true;
    }
    return in;
}
constexpr uint64_t kLanes = 0x8000002500000109ull;   // lane 37 and lane 0, not lane 6
}   // namespace

TEST(ScalarPairBitWrite, OneLaneLeavesOrJoinsASavedMask) {
    const std::vector<uint32_t> code = {
        0xd4c5001eu, 0x00020480u,   // v_cmp_ne_u32 s[30:31], 0, v2
        0xbea003ffu, 0x00000065u,   // s_mov_b32 s32, 0x65: bit 37
        0xbe9e1c20u,                // s_bitset0_b64 s[30:31], s32
        0xbea103ffu, 0x00000086u,   // s_mov_b32 s33, 0x86: bit 6
        0xbe9e1e21u,                // s_bitset1_b64 s[30:31], s33
        0xd5010001u, 0x00790280u,   // v_cndmask_b32 v1, 0, 1, s[30:31]
    };
    const LaneRun run = run_vector_op_per_lane(code, lanes_in(kLanes));
    ASSERT_TRUE(run.error.empty()) << run.error;
    const uint64_t left = (kLanes & ~(1ull << 37)) | 1ull << 6;
    for (uint32_t lane = 0; lane < 64; ++lane)
        EXPECT_EQ(run.d[lane], (left >> lane) & 1u) << "lane " << lane;
}

TEST(ScalarPairBitWrite, OneBitOfANumberChangesInItsWord) {
    for (const uint32_t word : {0u, 1u}) {
        const std::vector<uint32_t> code = {
            0xbe9e03ffu,        0xf0f0f0f0u,   // s_mov_b32 s30, ...
            0xbe9f03ffu,        0x0f0f0f0fu,   // s_mov_b32 s31, ...
            0xbea003ffu,        0x00000063u,   // s_mov_b32 s32, 0x63: bit 35
            0xbe9e1c20u,                // s_bitset0_b64 s[30:31], s32
            0xbe9e1e82u,                // s_bitset1_b64 s[30:31], 2
            0x7e02021eu + word,         // v_mov_b32 v1, s30 or s31
        };
        const LaneRun run = run_vector_op_per_lane(code, lanes_in(0));
        ASSERT_TRUE(run.error.empty()) << run.error;
        EXPECT_EQ(run.d[7], word ? 0x0f0f0f07u : 0xf0f0f0f4u) << "word " << word;
    }
}

// The loop of Onimusha's compute programs: take the first lane, drop it, until none is left.
TEST(ScalarPairBitWrite, AMaskIsWalkedLaneByLane) {
    const std::vector<uint32_t> code = {
        0xd4c5001eu, 0x00020480u,   // v_cmp_ne_u32 s[30:31], 0, v2
        0xbea20380u,                // s_mov_b32 s34, 0
        0xbea0141eu,                // top: s_ff1_i32_b64 s32, s[30:31]
        0xbe9e1c20u,                // s_bitset0_b64 s[30:31], s32
        0x80222022u,                // s_add_u32 s34, s34, s32
        0xbf13801eu,                // s_cmp_lg_u64 s[30:31], 0
        0xbf85fffbu,                // s_cbranch_scc1 top
        0x7e020222u,                // v_mov_b32 v1, s34
    };
    const LaneRun run = run_vector_op_per_lane(code, lanes_in(kLanes));
    ASSERT_TRUE(run.error.empty()) << run.error;
    uint32_t sum = 0;
    for (uint32_t lane = 0; lane < 64; ++lane) sum += (kLanes >> lane & 1u) ? lane : 0;
    for (uint32_t lane = 0; lane < 64; ++lane) EXPECT_EQ(run.d[lane], sum) << "lane " << lane;
}

// An ordinary vertex shader has no lane number to compare with.
TEST(ScalarPairBitWrite, AVertexShaderDoesNotGuessItsLane) {
    std::vector<uint32_t> code = {
        0xd4c5001eu, 0x00020080u,   // v_cmp_ne_u32 s[30:31], 0, v0
        0xbe9e1c80u,                // s_bitset0_b64 s[30:31], 0
        0xd5010001u, 0x00790280u,   // v_cndmask_b32 v1, 0, 1, s[30:31]
        0xf80008cfu, 0x01010101u, 0xbf810000u,
    };
    EXPECT_TRUE(prosper::gpu::recompile_vertex(code.data(), code.size()).empty());
    code[2] = 0xbf800000u;   // s_nop
    EXPECT_FALSE(prosper::gpu::recompile_vertex(code.data(), code.size()).empty());
}
