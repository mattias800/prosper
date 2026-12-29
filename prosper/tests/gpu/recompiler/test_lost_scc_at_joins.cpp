// A mask operation sets SCC when any lane of the wave is set, which one lane does not know. Where
// two paths meet and one of them left SCC that way, a read behind the join is refused by name. It
// used to read 0.
#include "gpu/recompiler/ir/vector_lane_harness.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace {
using namespace prosper::test::ir;
using Words = std::vector<uint32_t>;

constexpr uint32_t kSccIsOne = 0xbf068080u;   // s_cmp_eq_u32 0, 0
// s_buffer_load_dword s20, s[8:11], 256: a zero that no pass folds a branch on. The programs store
// their results below it.
constexpr uint32_t kLoad = 0xf4200504u, kLoadOffset = 0xfa000100u;
constexpr uint32_t kSccIsZero = 0xbf078014u;   // s_cmp_lg_u32 s20, 0
constexpr uint32_t kCompare = 0x7d820482u;   // v_cmp_lt_u32 vcc, 2, v2
constexpr uint32_t kSelect = 0x85048281u;   // s_cselect_b32 s4, 1, 2
constexpr uint32_t kMove = 0x7e020204u;   // v_mov_b32 v1, s4

constexpr uint32_t kNop = 0xbf800000u;

struct Wave {
    uint32_t lanes;
    uint32_t mask;   // s_and s36, exec, vcc
    uint32_t narrow;   // s_and exec, exec, vcc
};
constexpr Wave kWave64{64, 0x87a46a7eu, 0x87fe6a7eu};
constexpr Wave kWave32{32, 0x87246a7eu, 0x877e6a7eu};

// v2 is 0 to 4, so v_cmp_lt_u32 2 is true in some lanes and false in others.
LaneRun run(const Words& code, const Wave& wave) {
    LaneInputs in;
    for (uint32_t lane = 0; lane < wave.lanes; ++lane) {
        in.s0.push_back(lane % 5u);
        in.s1.push_back(0);
        in.old_d.push_back(0);
        in.active.push_back(true);
    }
    LaneProgram program = lane_program(code, wave.lanes, wave.lanes);
    // Every lane is active: the loops below want an EXEC nothing has narrowed.
    std::ranges::replace(program.code, 0x7daa0880u, kNop);
    const uint64_t address = lane_harness_address();
    const auto module = prosper::gpu::recompile_compute(
        program.code.data(), program.code.size(), &program.table, program.config,
        {prosper::gpu::RecompileDiagnosticStage::Compute, address});
    if (module.empty()) return {{}, prosper::gpu::last_terminal_reject_reason(address)};
    bpermute_oracle::Interpreter vm(module);
    auto out = vm.run_buffers(wave.lanes, {{3, lane_buffer(in)}}, 3);
    if (!vm.error.empty()) return {{}, vm.error};
    out.resize(wave.lanes);
    return {out, {}};
}

void refuses(const Words& code, const Wave& wave) {
    const LaneRun got = run(code, wave);
    EXPECT_TRUE(got.d.empty()) << "lane 0 has " << got.d[0];
    // The dispatcher can refuse the read before a marker reaches it, by its facts or by the word.
    EXPECT_TRUE(got.error.find("scc was written, its value was not kept") != std::string::npos ||
                got.error.find("unresolved=[no-value scc]") != std::string::npos ||
                got.error.find("reason=defined-word-not-kept") != std::string::npos)
        << got.error;
}

void gives(const Words& code, const Wave& wave, uint32_t value) {
    const LaneRun got = run(code, wave);
    EXPECT_EQ(got.d, Words(wave.lanes, value)) << got.error;
}

// if (!SCC) { masks }; then the select.
Words one_arm(uint32_t before, const Wave& wave, uint32_t after_the_mask) {
    return {kLoad,     kLoadOffset,    before,  kCompare, 0xbf850002u,
            wave.mask, after_the_mask, kSelect, kMove};
}

// The mask operation is in one of the arms. The one ahead makes s36 a mask on both paths.
Words two_arms(bool mask_first, const Wave& wave) {
    const uint32_t first = mask_first ? wave.mask : kSccIsOne;
    const uint32_t second = mask_first ? kSccIsOne : wave.mask;
    return {kLoad, kLoadOffset, kCompare, wave.mask, kSccIsZero, 0xbf850002u,
            first, 0xbf820001u, second,   kSelect,   kMove};
}

// do { select; exec = exec && s22 < v2; s22++ } while (exec).
Words lanes_leave(const Wave& wave) {
    return {
        0xbe960380u,   // 0 s22 = 0
        kSccIsOne,   // 1
        kSelect,   // 2 loop:
        0x4a020204u,   // 3 v_add_nc_u32 v1, s4, v1
        0x80168116u,   // 4 s22++
        0x7d820416u,   // 5 v_cmp_lt_u32 vcc, s22, v2
        wave.narrow,   // 6
        0xbf89fffau,   // 7 s_cbranch_execnz 2
    };
}
}   // namespace

TEST(LostSccAtJoins, AnIfWithAMaskOperationInItsArm) {
    for (const Wave& wave : {kWave64, kWave32}) {
        refuses(one_arm(kSccIsZero, wave, kNop), wave);
        gives(one_arm(kSccIsZero, wave, kSccIsOne), wave, 1);
        gives(one_arm(kSccIsZero, wave, kSccIsZero), wave, 2);
    }
}

// The arm sets SCC, and the path around it still has the mask operation's.
TEST(LostSccAtJoins, AnIfBehindAMaskOperation) {
    for (const Wave& wave : {kWave64, kWave32})
        refuses({kCompare, wave.mask, 0xbf860001u /* s_cbranch_vccz */, kSccIsOne, kSelect, kMove},
                wave);
}

TEST(LostSccAtJoins, EitherArmOfAnIfElse) {
    for (const Wave& wave : {kWave64, kWave32})
        for (const bool first : {true, false}) refuses(two_arms(first, wave), wave);
}

TEST(LostSccAtJoins, TheHeaderOfALoopThatEndsInAMaskOperation) {
    for (const Wave& wave : {kWave64, kWave32}) refuses(lanes_leave(wave), wave);
}

// s22 = 0; do { select; v1 = s4; s22++ } while (s22 < 2), behind a mask operation.
TEST(LostSccAtJoins, TheHeaderOfALoopBehindAMaskOperation) {
    for (const Wave& wave : {kWave64, kWave32})
        refuses({kCompare, wave.mask, 0xbe960380u, kSelect, kMove, 0x80168116u, 0xbf0a8216u,
                 0xbf85fffbu /* s_cbranch_scc1 to the select */},
                wave);
}

// Two loops that share blocks: only the dispatcher runs this, and a dispatcher edge keeps SCC in a
// variable. The program behind it is in the same dispatcher.
Words behind_two_entries(Words rest) {
    Words code{0x7e060280u,   // 0 v3 = 0
               0x7d840080u,   // 1 v_cmp_eq_u32 vcc, 0, v0
               0xbf860001u,   // 2 s_cbranch_vccz 4
               0x7e060281u,   // 3 v3 = 1
               0x7d840681u,   // 4 v_cmp_eq_u32 vcc, 1, v3
               0xbf870001u,   // 5 s_cbranch_vccnz 7
               0xbf82fffcu};   // 6 s_branch 3
    code.insert(code.end(), rest.begin(), rest.end());
    return code;
}

TEST(LostSccAtJoins, AnEdgeOfTheDispatcher) {
    for (const Wave& wave : {kWave64, kWave32}) {
        refuses(behind_two_entries(one_arm(kSccIsZero, wave, kNop)), wave);
        gives(behind_two_entries(one_arm(kSccIsZero, wave, kSccIsOne)), wave, 1);
    }
}

// Either arm of an if/else has the mask operation; a loop on s22 with the select follows.
Words before_a_loop(bool mask_first) {
    constexpr uint32_t mask = 0x87ea6a7eu;   // s_and_b64 vcc, exec, vcc
    const uint32_t first = mask_first ? mask : kSccIsOne;
    const uint32_t second = mask_first ? kSccIsOne : mask;
    return {kLoad,       kLoadOffset, kCompare, 0xbe960380u /* s22 = 0 */,
            kSccIsZero,  0xbf850002u, first,    0xbf820001u,
            second,      kSelect,     kMove,    0x80168116u /* s22++ */,
            0xbf0a8216u, 0xbf85fffbu};
}

// Wave32 refuses this one for the lane mask itself, which only one of the arms changes.
TEST(LostSccAtJoins, AnIfElseInFrontOfALoop) {
    for (const bool first : {true, false}) refuses(before_a_loop(first), kWave64);
}

// A pixel loop with two ways out: the check at its top, and a break in its body.
std::string why_two_exits_are_refused(uint32_t in_check, uint32_t in_body) {
    const Words code{
        0x7e000280u,   // 0 v0 = 0
        0xbe80047eu,   // 1 s[0:1] = exec
        0xbefe0400u,   // 2 loop: exec = s[0:1]
        0x7dac0080u,   // 3 v_cmpx_ge_u32 0, v0
        in_check,   // 4
        0xbf880004u,   // 5 s_cbranch_execz 10
        in_body,   // 6
        0xbefe0480u,   // 7 exec = 0
        0xbf880001u,   // 8 s_cbranch_execz 10
        0xbf82fff8u,   // 9 s_branch 2
        0xbefe0400u,   // 10 exec = s[0:1]
        0x850680f2u,   // 11 s_cselect_b32 s6, 1.0, 0
        0x7e020206u,   // 12 v1 = s6
        0x7e040280u,   // 13 v2 = 0
        0x7e0602f2u,   // 14 v3 = 1.0
        0xf800180fu, 0x03020100u, 0xbf810000u,   // 15 exp mrt0
    };
    const uint64_t address = lane_harness_address();
    const auto module = prosper::gpu::recompile_fragment(
        code.data(), code.size(), nullptr, nullptr, UINT32_MAX, nullptr, false,
        {prosper::gpu::RecompileDiagnosticStage::Fragment, address});
    return module.empty() ? prosper::gpu::last_terminal_reject_reason(address) : "";
}

TEST(LostSccAtJoins, EitherExitOfALoopWithABreak) {
    constexpr uint32_t mask = 0x8784007eu;   // s_and_b64 s[4:5], exec, s[0:1]
    constexpr const char* reason = "scc was written, its value was not kept";
    EXPECT_NE(why_two_exits_are_refused(mask, kSccIsOne).find(reason), std::string::npos);
    EXPECT_NE(why_two_exits_are_refused(kSccIsOne, mask).find(reason), std::string::npos);
    EXPECT_EQ(why_two_exits_are_refused(kSccIsOne, kSccIsOne), "");
}

// Not SCC, but the same loops: a mask that the body makes again was refused in silence. Nothing reads
// it from the loop on, so it is only a word there. The SCC the loop leaves is what stays refused.
TEST(LostSccAtJoins, ADeadWave32MaskDoesNotKeepTheLoopFromRunning) {
    Words code{kCompare,
               kWave32.mask,
               0xbe960380u /* s22 = 0 */,
               kWave32.mask,
               0x4a020281u /* v1++ */,
               0x80168116u /* s22++ */,
               0x7d820416u /* v_cmp_lt_u32 vcc, s22, v2 */,
               kWave32.narrow,
               0xbf89fffau /* s_cbranch_execnz to the mask */};
    Words turns;
    for (uint32_t lane = 0; lane < kWave32.lanes; ++lane) turns.push_back(std::max(1u, lane % 5u));
    const LaneRun dispatched = run(code, kWave32);
    EXPECT_EQ(dispatched.d, turns) << dispatched.error;
    code.insert(code.end(), {kSelect, kMove});
    const LaneRun refused = run(code, kWave32);
    EXPECT_TRUE(refused.d.empty());
    EXPECT_NE(refused.error.find("scc is live after a per-invocation loop"), std::string::npos)
        << refused.error;
}
