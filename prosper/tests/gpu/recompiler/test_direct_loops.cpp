// A loop that goes round by way of a flag in a VGPR, and the same loop with its branch written out.
#include "gpu/recompiler/direct_loops.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <vector>

namespace {
using Words = std::vector<uint32_t>;
using Changed = std::map<uint32_t, uint32_t>;

constexpr uint32_t kNop = 0xBF800000u;
constexpr uint32_t kHead = 4, kGuard = 16, kSelect = 18, kLatch = 21, kExit = 22;

// Requiem's loop over the material indices of a wave: v10 is the flag, s[6:7] the lanes to serve.
Words loop() {
    return {0xBEFE0A7Eu,   //  0 s_wqm_b64 exec, exec
            0x7E140280u,   //  1 v_mov_b32 v10, 0
            0xBE86047Eu,   //  2 s_mov_b64 s[6:7], exec
            0xBE84047Eu,   //  3 s_mov_b64 s[4:5], exec
            0x7DA41480u,   //  4 v_cmpx_eq_u32 0, v10
            0xBF880010u,   //  5 s_cbranch_execz 22
            0xBEEA1406u,   //  6 s_ff1_i32_b64 vcc_lo, s[6:7]
            0xD760006Au, 0x0000D509u,   //  7 v_readlane_b32 vcc_lo, v9, vcc_lo
            0x7D8412F9u, 0x0686886Au,   //  9 v_cmp_eq_u32 s[8:9], vcc_lo, v9
            0x7E0C026Au,   // 11 v_mov_b32 v6, vcc_lo
            0xD501000Au, 0x00210481u,   // 12 v_cndmask_b32 v10, 1, 2, s[8:9]
            0x8A860806u,   // 14 s_andn2_b64 s[6:7], s[6:7], s[8:9]
            0x7DA41481u,   // 15 v_cmpx_eq_u32 1, v10
            0xBF880005u,   // 16 s_cbranch_execz 22
            0xBF138006u,   // 17 s_cmp_lg_u64 s[6:7], 0
            0x85EA807Eu,   // 18 s_cselect_b64 vcc, exec, 0
            0x021500F9u, 0x86860683u,   // 19 v_cndmask_b32 v10, 3, 0, vcc
            0xBF82FFEEu,   // 21 s_branch 4
            0xBEFE0404u,   // 22 s_mov_b64 exec, s[4:5]
            0xBF810000u};
}

// The words that change, by position.
Changed direct(const Words& code) {
    const Words out = prosper::gpu::with_direct_loops(code.data(), code.size(), 64);
    Changed changed;
    EXPECT_TRUE(out.empty() || out.size() == code.size());
    for (uint32_t i = 0; i < out.size(); ++i)
        if (out[i] != code[i]) changed.emplace(i, out[i]);
    return changed;
}

Words with(uint32_t at, uint32_t word) {
    Words code = loop();
    code[at] = word;
    return code;
}
const uint32_t kRound = 0xBF85FFF0u;   // s_cbranch_scc1 6
}   // namespace

TEST(DirectLoops, TheFlagIsTheSccItWasMadeFrom) {
    EXPECT_EQ(direct(loop()), (Changed{{kHead, kNop}, {kHead + 1, kNop}, {kLatch, kRound}}));
    // Turned twice: s_cselect_b64 vcc, 0, exec; v_cndmask_b32 v10, 0, 3, vcc. Then turned once.
    Words other = with(kSelect, 0x85EA7E80u);
    other[kSelect + 1] = 0x021506F9u, other[kSelect + 2] = 0x86860680u;
    EXPECT_EQ(direct(other)[kLatch], kRound);
    other[kSelect + 1] = 0x021500F9u, other[kSelect + 2] = 0x86860683u;
    EXPECT_EQ(direct(other)[kLatch], 0xBF84FFF0u) << "s_cbranch_scc0";
}

TEST(DirectLoops, AnEntryThatMayFailTheTestKeepsIt) {
    EXPECT_EQ(direct(with(1, 0x7E140281u)), (Changed{{kLatch, kRound}})) << "v_mov_b32 v10, 1";
    EXPECT_EQ(direct(with(1, 0x7E140309u)), (Changed{{kLatch, kRound}})) << "v_mov_b32 v10, v9";
    EXPECT_EQ(direct(with(0, 0xBEFE040Cu)), (Changed{{kLatch, kRound}}))
        << "s_mov_b64 exec, s[12:13]";
}

// Behind the loop the program may start over, with the EXEC it has there: perhaps none.
TEST(DirectLoops, AStartThatIsJumpedToIsNotTheLaunch) {
    Words code = loop();
    code.insert(code.end() - 1, {0xBF068004u,   // 23 s_cmp_eq_u32 s4, 0
                                 0xBF85FFE7u});   // 24 s_cbranch_scc1 0
    EXPECT_EQ(direct(code), (Changed{{kLatch, kRound}}));
}

TEST(DirectLoops, WhatIsNotThisLoopStays) {
    EXPECT_EQ(direct(with(kExit, kNop)), Changed{}) << "the exit runs with the EXEC of the test";
    EXPECT_EQ(direct(with(kGuard, kNop)), Changed{}) << "without a lane the loop ends";
    EXPECT_EQ(direct(with(kSelect, 0x85EAC17Eu)), Changed{}) << "s_cselect_b64 vcc, exec, -1";
    EXPECT_EQ(direct(with(kSelect, 0x85EA8014u)), Changed{}) << "s_cselect_b64 vcc, s[20:21], 0";
    EXPECT_EQ(direct(with(kHead, 0x7DA41482u)), Changed{}) << "the head asks for 2";
    EXPECT_EQ(direct(with(kHead, 0x7D841480u)), Changed{}) << "v_cmp leaves EXEC";
    // SCC is another one at the branch: s_cmp_eq_u32 s4, 0 behind the select.
    Words later = loop();
    later.insert(later.begin() + kLatch, 0xBF068004u);
    later[kHead + 1] = 0xBF880011u, later[kGuard] = 0xBF880006u, later[kLatch + 1] = 0xBF82FFEDu;
    EXPECT_EQ(direct(later), Changed{});
}
