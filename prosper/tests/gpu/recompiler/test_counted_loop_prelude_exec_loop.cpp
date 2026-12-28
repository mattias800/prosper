// test_counted_loop_prelude_exec_loop — a counted SCC loop preceded by a bottom-tested EXEC loop.
//
// Kena's compute program 0x5006fb0000 runs a per-lane do-while before its counted loop:
//
//     L:     s_cbranch_execz DONE           ; header exit
//            v_cmpx_lt_u32 sI, sN           ; uniform bound
//            s_cbranch_execz DONE           ; break
//            ...                            ; body
//            s_andn2_b64 exec, exec, vcc    ; lanes leave one by one
//            s_cbranch_execnz L             ; bottom-tested back-edge
//     DONE:  s_mov_b64 exec, saved
//            ... s_cmp / s_cbranch_scc0 / s_branch counted loop ...
//
// `detect_counted_loop` counts only s_branch and SCC back-edges, so it claims the SCC loop and
// never sees the EXEC loop. The counted-loop route then scans its prelude for forward ifs WITHOUT
// loop information, which declines `unclaimed execnz`, and that refusal used to be final although
// nothing had been emitted and the general route (divergent loops, then forward ifs) handles both
// loops. The route now declines instead of refusing, and the general route compiles the program.
//
// The kernels are hand-written and assembled with llvm-mc -mcpu=gfx1030 -mattr=+wavefrontsize64
// (encodings and branch displacements are the assembler's). Every lane executes, and the result is
// checked per lane: a lane that ran the EXEC loop the wrong number of times, or skipped the counted
// loop, reads a different number.
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <gtest/gtest.h>
#include "fixtures/compute_runner.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <unordered_set>
#include <vector>

using namespace prosper::gpu;

namespace {

constexpr uint32_t kLanes = 64;

// x = lane; acc = 0; save EXEC; i = 0; n = 6
// L:    execz DONE; v_cmpx_lt_u32 i, n; execz DONE; acc += 1; i += 1;
//       vcc = (x < i); exec &= ~vcc; execnz L
// DONE: restore EXEC; c = 0
// C:    s_cmp_lt_u32 c, 3; scc0 END; acc += 10; c += 1; s_branch C
// END:  out = float(acc)
// Lane x runs the EXEC loop min(x + 1, 6) times, then the counted loop adds 30.
const uint32_t kExecLoopThenCountedLoop[] = {
    0x7E000F00u, 0x7E060280u, 0xBE8E047Eu, 0xBE960380u, 0xBE970386u, 0xBF880008u,
    0xD4D1007Eu, 0x00002E16u, 0xBF880005u, 0x4A060681u, 0x80168116u, 0x7D880016u,
    0x8AFE6A7Eu, 0xBF89FFF7u, 0xBEFE040Eu, 0xBE940380u, 0xBF0A8314u, 0xBF840003u,
    0x4A06068Au, 0x80148114u, 0xBF82FFFBu, 0x7E060D03u, 0xBF810000u,
};
constexpr uint32_t kCountedHeaderPc = 16;   // s_cmp_lt_u32 s20, 3
constexpr uint32_t kExecBackedgePc = 13;   // s_cbranch_execnz L

// Control: the same EXEC loop with no counted loop after it. It never takes the counted-loop route,
// so it shows the general route can lower the prelude's loop on its own.
const uint32_t kExecLoopAlone[] = {
    0x7E000F00u, 0x7E060280u, 0xBE8E047Eu, 0xBE960380u, 0xBE970386u, 0xBF880008u,
    0xD4D1007Eu, 0x00002E16u, 0xBF880005u, 0x4A060681u, 0x80168116u, 0x7D880016u,
    0x8AFE6A7Eu, 0xBF89FFF7u, 0xBEFE040Eu, 0x7E060D03u, 0xBF810000u,
};

template <size_t N>
std::vector<Rdna2Inst> decode(const uint32_t (&code)[N]) {
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code, N, ins);
    return ins;
}

template <size_t N>
std::vector<uint32_t> compile(const uint32_t (&code)[N]) {
    return recompile_valu(code, N, /*num_inputs*/ 1, /*out_vgpr*/ 3);
}

std::vector<float> lane_indices() {
    std::vector<float> input(kLanes);
    for (uint32_t lane = 0; lane < kLanes; ++lane) input[lane] = static_cast<float>(lane);
    return input;
}

}   // namespace

// The fixture must reach the route this test is about. If either premise stops holding, the
// executed test below could pass without ever exercising the decline.
TEST(CountedLoopPreludeExecLoop, FixtureTakesTheCountedRouteAndItsPreludeScanRefuses) {
    const std::vector<Rdna2Inst> ins = decode(kExecLoopThenCountedLoop);
    const CountedLoop loop = detect_counted_loop(ins);
    ASSERT_TRUE(loop.found) << "the SCC loop must be claimed by the counted-loop route";
    EXPECT_EQ(loop.header_pc, kCountedHeaderPc);

    // The prelude as the counted-loop route scans it: everything before the header, ended by an
    // artificial end marker, and no loop information.
    std::vector<Rdna2Inst> preloop;
    for (const auto& in : ins)
        if (!in.is_end && in.pc < loop.header_pc) preloop.push_back(in);
    Rdna2Inst end;
    end.pc = loop.header_pc;
    end.is_end = true;
    preloop.push_back(end);
    bool rejected = false;
    std::unordered_set<uint32_t> safe;
    detect_forward_ifs(preloop, /*allow_vcc*/ false, kExecLoopThenCountedLoop,
                       std::size(kExecLoopThenCountedLoop), &safe, nullptr, &rejected,
                       /*compute_wave_branches*/ true);
    EXPECT_TRUE(rejected) << "the prelude's execnz back-edge at pc " << kExecBackedgePc
                          << " must be what the counted-loop route cannot structure";

    ASSERT_FALSE(detect_counted_loop(decode(kExecLoopAlone)).found)
        << "control: without the SCC loop the counted-loop route is never taken";
}

TEST(CountedLoopPreludeExecLoop, ControlTheGeneralRouteLowersTheExecLoopAlone) {
    const std::vector<uint32_t> spv = compile(kExecLoopAlone);
    ASSERT_FALSE(spv.empty()) << "the general route must lower the EXEC do-while, or the next "
                                 "test's fall-back has nothing to fall back to";
    const std::vector<float> got = prosper::test::run_compute(spv, lane_indices(), kLanes, kLanes);
    if (got.empty()) GTEST_SKIP() << "no Vulkan compute device";
    for (uint32_t lane = 0; lane < kLanes; ++lane)
        EXPECT_FLOAT_EQ(got[lane], static_cast<float>(std::min(lane + 1u, 6u))) << "lane " << lane;
}

TEST(CountedLoopPreludeExecLoop, FallsBackToTheGeneralRouteAndRunsBothLoops) {
    const std::vector<uint32_t> spv = compile(kExecLoopThenCountedLoop);
    ASSERT_FALSE(spv.empty())
        << "a prelude the counted-loop route cannot structure must fall back, not refuse";
    const std::vector<float> got = prosper::test::run_compute(spv, lane_indices(), kLanes, kLanes);
    if (got.empty()) GTEST_SKIP() << "no Vulkan compute device";
    for (uint32_t lane = 0; lane < kLanes; ++lane)
        EXPECT_FLOAT_EQ(got[lane], static_cast<float>(std::min(lane + 1u, 6u) + 30u))
            << "lane " << lane;
}

namespace {

// v0 = lane; v3 = 0; s20 = choice; if (s20 == 1) s[30:31] = 8 > v0; else <other arm>; <after>
// for (s22 = 0; s22 < 3; ++s22) <body: v3 += 10>; out = float(v3 + (s[30:31] ? 1 : 0))
std::vector<uint32_t> choice_before_loop(uint32_t choice, const std::vector<uint32_t>& other_arm,
                                         const std::vector<uint32_t>& after,
                                         const std::vector<uint32_t>& body = {0x4a06068au}) {
    std::vector<uint32_t> code = {0x7e000f00u, 0x7e060280u, 0xbe940380u | choice, 0xbf068114u,
                                  0xbf840003u, 0xd4c4001eu, 0x00020088u,          0xbf820000u};
    code.back() |= static_cast<uint32_t>(other_arm.size());
    code.insert(code.end(), other_arm.begin(), other_arm.end());
    code.insert(code.end(), after.begin(), after.end());
    const auto words = static_cast<uint32_t>(body.size());
    code.insert(code.end(), {0xbe960380u, 0xbf0a8316u, 0xbf840002u + words});
    code.insert(code.end(), body.begin(), body.end());
    code.insert(code.end(), {0x81168116u, 0xbf82fffcu - words, 0xd5010004u, 0x00790280u,
                             0x4a060903u, 0x7e060d03u, 0xbf810000u});
    return code;
}
std::vector<uint32_t> mask_of_4() {
    return {0xd4c4001eu, 0x00020084u};
}
std::vector<uint32_t> mask_of_16() {
    return {0xd4c4001eu, 0x00020090u};
}
std::vector<uint32_t> no_mask() {
    return {0x7e0a0280u};
}   // v_mov_b32 v5, 0
std::vector<uint32_t> nop() {
    return {0xbf800000u};
}

void expect_mask_of(const std::vector<uint32_t>& code, uint32_t lanes_in_mask) {
    const auto spv = recompile_valu(code.data(), code.size(), 1, 3);
    ASSERT_FALSE(spv.empty());
    const auto got = prosper::test::run_compute(spv, lane_indices(), kLanes, kLanes);
    if (got.empty()) GTEST_SKIP() << "no Vulkan compute device";
    for (uint32_t lane = 0; lane < kLanes; ++lane)
        EXPECT_EQ(got[lane], lane < lanes_in_mask ? 31.0f : 30.0f) << "lane " << lane;
}

}   // namespace

// Hi-Fi Rush's NGG programs pick a vertex format this way and keep a mask in each arm.
TEST(CountedLoopPreludeChoice, TheMaskOfTheArmThatRanIsReadBehindTheLoop) {
    expect_mask_of(choice_before_loop(1, mask_of_16(), nop()), 8);
    expect_mask_of(choice_before_loop(0, mask_of_16(), nop()), 16);
}

// The loop reads the mask itself: v4 = s[30:31] ? 10 : 0; v3 += v4.
TEST(CountedLoopPreludeChoice, TheLoopReadsTheMaskOfTheArmThatRan) {
    const std::vector<uint32_t> body = {0xd5010004u, 0x00791480u, 0x4a060903u};
    for (const uint32_t choice : {1u, 0u}) {
        const auto code = choice_before_loop(choice, mask_of_16(), nop(), body);
        const auto spv = recompile_valu(code.data(), code.size(), 1, 3);
        ASSERT_FALSE(spv.empty());
        const auto got = prosper::test::run_compute(spv, lane_indices(), kLanes, kLanes);
        if (got.empty()) GTEST_SKIP() << "no Vulkan compute device";
        for (uint32_t lane = 0; lane < kLanes; ++lane)
            EXPECT_EQ(got[lane], lane < (choice ? 8u : 16u) ? 31.0f : 0.0f) << "lane " << lane;
    }
}

// The loop reads a dword of the mask, v3 += s30: the word of the arm that ran, or no module.
TEST(CountedLoopPreludeChoice, ADwordOfTheMaskIsNeverAnotherArms) {
    for (const uint32_t choice : {1u, 0u}) {
        const auto code = choice_before_loop(choice, mask_of_16(), nop(), {0x4a06061eu});
        const auto spv = recompile_valu(code.data(), code.size(), 1, 3);
        if (spv.empty()) continue;
        const auto got = prosper::test::run_compute(spv, lane_indices(), kLanes, kLanes);
        if (got.empty()) GTEST_SKIP() << "no Vulkan compute device";
        const float word = choice ? 255.0f : 65535.0f;
        for (uint32_t lane = 0; lane < kLanes; ++lane)
            EXPECT_EQ(got[lane], 3 * word + (lane < (choice ? 8u : 16u) ? 1.0f : 0.0f));
    }
}

TEST(CountedLoopPreludeChoice, AMaskOfOneArmMayBeReplacedBeforeItsRead) {
    expect_mask_of(choice_before_loop(1, no_mask(), mask_of_4()), 4);
    expect_mask_of(choice_before_loop(0, no_mask(), mask_of_4()), 4);
}

TEST(CountedLoopPreludeChoice, AMaskOnlyOneArmWroteIsNotInvented) {
    const auto code = choice_before_loop(1, no_mask(), nop());
    EXPECT_TRUE(recompile_valu(code.data(), code.size(), 1, 3).empty());
}

// A constant table behind the program, addressed anew in every iteration of a bottom-tested loop
// that two ifs precede:
//   s0 = 0; v1 = 0; if (s1 == 5) v1 += 1; if (s1 == 6) v1 += 2
//   L: s_getpc_b64 s[4:5]; s4 += 0x40; s[4:7] = V# of 16 bytes; v1 += table[s0]; if (++s0 < 4) goto L; export v1
// Code before the loop is emitted as a body of its own. It must keep what was proven over the whole
// program: on its own it has no table, and the loop's s_getpc_b64 was then refused (Astro Bot
// 0x500694000).
TEST(CountedLoopPreludeExecLoop, ATableReadInTheLoopIsTheWholeProgramsFact) {
    const uint32_t code[] = {
        0xbe800380u, 0x7e020280u, 0xbe810385u, 0xbf068501u, 0xbf840001u, 0x060202f2u, 0xbf068601u,
        0xbf840001u, 0x060202f4u, 0x7e040280u, 0xbe841f00u, 0x800404c0u, 0x82050580u, 0x8f6a8200u,
        0xbe8703ffu, 0x10005004u, 0xb0060010u, 0xf4200202u, 0xd4000000u, 0xbf8cc07fu, 0x06020208u,
        0x81008100u, 0xbf048400u, 0xbf85fff2u, 0xf800180fu, 0x01010101u, 0xbf810000u, 0x3f800000u,
        0x40000000u, 0x40400000u, 0x41000000u};
    const auto module = recompile_fragment(code, std::size(code));
    ASSERT_FALSE(module.empty());
    for (size_t entry = std::size(code) - 4; entry < std::size(code); ++entry)
        EXPECT_NE(std::ranges::find(module, code[entry]), module.end())
            << "a constant of the table";
}
