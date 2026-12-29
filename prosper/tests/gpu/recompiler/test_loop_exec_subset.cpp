// #5039: a word defined before a loop and accumulated inside it stays defined in the lanes the loop
// reads it from, when every back edge keeps EXEC within the loop's preheader EXEC.
//
// The fixture is test_fragment_loop_mask_exec's nested loop: v8 is zeroed under the outer loop's
// EXEC, then incremented and compared inside an inner loop that narrows EXEC through a VOPC mask
// (`s_mov_b64 exec, s[92:93]`, `s_andn2_b64 exec, s[92:93], vcc`) rather than a CMPX, and that
// leaves through an interior VCCZ break. The walk proves the inner header EXEC within the outer
// owner of v8 by induction (rdna2_loop_exec_subset.cpp): assumed at the header, checked at the back
// edge. Each refused twin differs in one place:
//   - the back edge widens EXEC: the inner loop's final S_ANDN2 starts from the outer entry's saved
//     EXEC (s[88:89]) instead of the inner mask, so the induction step fails;
//   - the definition happens on only one preheader path: a scalar branch may skip the v8 zeroing.
// The positive arm carries the same two inserted words with the branch replaced by S_NOP, so every
// arm has the same PCs and branch offsets.
#include "gpu/recompiler/fragment_mask_words_off.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace {
const prosper::gpu::FragmentMaskWordsOff kOtherAttemptsOnly;
using namespace prosper::gpu;

constexpr uint32_t kSkipDefinition = 0xbf850001u;   // s_cbranch_scc1 +1: skips v_mov_b32 v8, 0
constexpr uint32_t kNop = 0xbf800000u;
constexpr uint32_t kInnerAndn2 = 0x8afe6a5cu;   // s_andn2_b64 exec, s[92:93], vcc
constexpr uint32_t kWidenedAndn2 = 0x8afe6a58u;   // s_andn2_b64 exec, s[88:89], vcc

std::vector<uint32_t> program(bool skip_definition = false, bool widen_back_edge = false) {
    return {
        0xbed40380u,
        0xbed50380u,
        0xbed8047eu,   // s84 = s85 = 0; s[88:89] = entry EXEC
        0xd7650007u,
        0x000100c1u,
        0xd7660007u,
        0x00020ec1u,   // v7 = lane id
        0x36120e83u,
        0x4a121281u,
        0x36160e81u,
        0x7e140280u,   // v9 = (v7&3)+1, v11 = v7&1, v10 = 0
        0xbf88001bu,   // outer header: s_cbranch_execz -> exit
        0xbf068080u,   // s_cmp_eq_u32 0, 0
        skip_definition ? kSkipDefinition : kNop,
        0x7e100280u,   // v_mov_b32 v8, 0: the definition made before the inner loop
        0xd4c2005cu,
        0x0002150bu,
        0xbefe045cu,
        0xbed6047eu,   // EXEC = parity lanes
        0xbf88000du,   // inner header: s_cbranch_execz -> inner exit
        0xd4c6005cu,
        0x00010109u,
        0x8ac47e54u,
        0xbeea045cu,
        0x88d4445cu,
        0xbefe045cu,
        0xbf860006u,   // s_cbranch_vccz: interior break
        0x4a101081u,   // v_add_nc_u32 v8, 1, v8: accumulated inside the loop
        0x7d8c1308u,   // v_cmp_ge_u32 vcc, v8, v9: the fresh predicate reading it
        widen_back_edge ? kWidenedAndn2 : kInnerAndn2,
        0x8aea5c54u,
        0x88d46a5cu,
        0xbf89fff2u,   // inner back edge: s_cbranch_execnz -> inner header
        0xbefe0458u,
        0x4a141481u,
        0xd4c1006au,
        0x0001050au,
        0xbefe046au,
        0xbf89ffe4u,   // outer back edge: s_cbranch_execnz -> outer header
        0xbefe0458u,
        0x87ea5854u,
        0xd5010000u,
        0x01a9e480u,
        0x7e0202f2u,
        0x7e040280u,
        0x7e0602f2u,
        0xf800080fu,
        0x03020100u,
        0xbf810000u,
    };
}

// v8 is written under a narrowed EXEC, and read under it again behind `loop`, which counts VCC_LO up.
// The loop at the end is there because a program with one loop takes the counted form.
std::vector<uint32_t> around_scalar_loop(const std::vector<uint32_t>& loop) {
    std::vector<uint32_t> words = {
        0xd7650007u, 0x000100c1u, 0xd7660007u, 0x00020ec1u,   // v7 = lane id
        0x7e120281u,   // v9 = 1
        0x7d8c0e81u,   // v_cmp_ge_u32 vcc, 1, v7
        0xbed4246au,   // s_and_saveexec_b64 s[84:85], vcc
        0x7e100280u,   // v8 = 0
        0xbeea0380u,   // s_mov_b32 vcc_lo, 0
    };
    words.insert(words.end(), loop.begin(), loop.end());
    words.insert(words.end(), {
                                  0x7d8c1308u,   // v_cmp_ge_u32 vcc, v8, v9
                                  0xbefe0454u,   // s_mov_b64 exec, s[84:85]
                                  0xd5010000u,
                                  0x01a9e480u,   // v_cndmask_b32 v0, 0, 1.0, vcc
                                  0xbeda0380u,
                                  0x805a815au,
                                  0xbf0a835au,
                                  0xbf85fffdu,   // s90 = 0; do ++s90 while (s90 < 3)
                                  0x7e0202f2u,
                                  0x7e040280u,
                                  0x7e0602f2u,
                                  0xf800080fu,
                                  0x03020100u,
                                  0xbf810000u,
                              });
    return words;
}

std::vector<uint32_t> scalar_loop(uint32_t in_loop) {
    return around_scalar_loop({
        in_loop,
        0x806a816au,   // s_add_u32 vcc_lo, vcc_lo, 1
        0xbf0a836au,   // s_cmp_lt_u32 vcc_lo, 3
        0x4a101081u,   // v_add_nc_u32 v8, 1, v8
        0xbf85fffbu,   // s_cbranch_scc1 -> in_loop
    });
}

constexpr uint32_t kLiveAndn2 = 0x8ad86a58u;   // s_andn2_b64 s[88:89], s[88:89], vcc

// A switch inside a loop: s[88:89] holds the lanes still looping, and each lap ends by reloading
// EXEC from it. `leave` runs for all lanes of a lap, `leave_in_case` only when a case has lanes.
std::vector<uint32_t> live_mask_loop(uint32_t leave, uint32_t leave_in_case) {
    return around_scalar_loop({
        0xbed8047eu,   // s_mov_b64 s[88:89], exec
        0x7dac1081u,   // header: v_cmpx_ge_u32 1, v8
        0xbf88000cu,   // s_cbranch_execz -> exit
        0x7d8c1308u,   // v_cmp_ge_u32 vcc, v8, v9
        leave,
        0x8afe6a7eu,   // s_andn2_b64 exec, exec, vcc
        0xbf880008u,   // s_cbranch_execz -> exit: this join meets two masks inside a third
        0x4a101081u,   // v_add_nc_u32 v8, 1, v8
        0x7dac1081u,   // v_cmpx_ge_u32 1, v8
        0xbf880002u,   // s_cbranch_execz over the case
        0x7d8c1308u,   // v_cmp_ge_u32 vcc, v8, v9
        leave_in_case,
        0xbefe0458u,   // s_mov_b64 exec, s[88:89]
        kNop,
        0xbf82fff2u,   // s_branch -> header
    });
}

struct Result {
    std::vector<uint32_t> module;
    std::vector<std::pair<std::string, std::string>> rejects;
};

Result compile(const std::vector<uint32_t>& code, uint64_t address) {
    TerminalRejectCapture capture;
    auto module = recompile_fragment(code.data(), code.size(), nullptr, nullptr, UINT32_MAX,
                                     nullptr, false, {RecompileDiagnosticStage::Fragment, address});
    return {std::move(module), capture.take()};
}

// Match the reason and, when supplied, the instruction detail in the same terminal refusal.
bool rejected_with(const Result& result, const std::string& reason,
                   const std::string& detail = {}) {
    return std::any_of(result.rejects.begin(), result.rejects.end(), [&](const auto& reject) {
        return (reject.first == reason || reject.second.find(reason) != std::string::npos) &&
               reject.second.find(detail) != std::string::npos;
    });
}

}   // namespace

TEST(LoopExecSubset, ADefinitionBeforeTheLoopSurvivesItsAccumulation) {
    const auto result = compile(program(), 0x50390001u);
    EXPECT_FALSE(result.module.empty()) << testing::PrintToString(result.rejects);
}

TEST(LoopExecSubset, ABackEdgeThatWidensExecIsRefused) {
    const auto result = compile(program(false, true), 0x50390002u);
    EXPECT_TRUE(result.module.empty());
    EXPECT_TRUE(rejected_with(result, "loop-exec-subset-unproved"))
        << testing::PrintToString(result.rejects);
}

// A marching loop masks its lap with the loop's own scalar exit test, `s_cselect_b64 mask, exec, 0`.
// Selecting the wider EXEC saved outside the outer loop instead is no narrowing.
TEST(LoopExecSubset, ASelectOfExecOrNothingNarrows) {
    const auto selecting = [](uint32_t select) {
        auto code = program();
        code[20] = 0xbf068080u;   // s_cmp_eq_u32 0, 0    (was the inner loop's v_cmp, two words)
        code[21] = select;
        return code;
    };
    const auto narrowed = compile(selecting(0x85dc807eu /* s[92:93], exec, 0 */), 0x50390007u);
    EXPECT_FALSE(narrowed.module.empty()) << testing::PrintToString(narrowed.rejects);
    const auto swapped = compile(selecting(0x85dc7e80u /* s[92:93], 0, exec */), 0x50390008u);
    EXPECT_FALSE(swapped.module.empty()) << testing::PrintToString(swapped.rejects);
    const auto widened = compile(selecting(0x85dc8058u /* s[92:93], s[88:89], 0 */), 0x50390009u);
    EXPECT_TRUE(widened.module.empty());
    // v8 is undefined in the lanes the wider mask adds, and the compare behind it reads v8.
    EXPECT_TRUE(rejected_with(widened, "fabricated-fresh-mask-source", "pc=28 "))
        << testing::PrintToString(widened.rejects);
}

TEST(LoopExecSubset, ADefinitionOnOnlyOnePreheaderPathIsRefused) {
    const auto result = compile(program(true, false), 0x50390003u);
    EXPECT_TRUE(result.module.empty());
    EXPECT_TRUE(rejected_with(result, "fabricated-fresh-mask-source", "pc=28 "))
        << testing::PrintToString(result.rejects);
}

TEST(LoopExecSubset, AScalarLoopKeepsTheLanesAWordIsKnownIn) {
    const auto result = compile(scalar_loop(kNop), 0x50390004u);
    EXPECT_FALSE(result.module.empty()) << testing::PrintToString(result.rejects);
}

TEST(LoopExecSubset, ALoopThatEnablesEveryLaneDoesNot) {
    const auto result = compile(scalar_loop(0xbefe04c1u /* s_mov_b64 exec, -1 */), 0x50390005u);
    EXPECT_TRUE(result.module.empty());
    EXPECT_TRUE(rejected_with(result, "fabricated-fresh-mask-source", "pc=14 "))
        << testing::PrintToString(result.rejects);
}

// The back edge refuses an EXEC other than the preheader's. A join of two equal ones is not one.
TEST(LoopExecSubset, AnIfInAScalarLoopKeepsExec) {
    const auto result = compile(around_scalar_loop({
                                    0xbf0a836au,   // s_cmp_lt_u32 vcc_lo, 3
                                    0xbf840005u,   // s_cbranch_scc0 -> behind the loop
                                    0x806a816au,   // s_add_u32 vcc_lo, vcc_lo, 1
                                    0xbf06816au,   // s_cmp_eq_u32 vcc_lo, 1
                                    0xbf850001u,   // s_cbranch_scc1 +1
                                    0x4a101081u,   // v_add_nc_u32 v8, 1, v8
                                    0xbf82fff9u,   // s_branch -> the first compare
                                }),
                                0x50390006u);
    EXPECT_FALSE(result.module.empty()) << testing::PrintToString(result.rejects);
}

TEST(LoopExecSubset, ALiveMaskThatOnlyLosesLanesBoundsEveryLap) {
    // s_and_b64 with the pair on either side clears lanes as s_andn2_b64 does.
    for (uint32_t leave :
         {kLiveAndn2, 0x87d87e58u /* s[88:89] & exec */, 0x87d8587eu /* exec & s[88:89] */}) {
        const auto result = compile(live_mask_loop(kLiveAndn2, leave), 0x5039000au);
        EXPECT_FALSE(result.module.empty())
            << std::hex << leave << testing::PrintToString(result.rejects);
    }
}

TEST(LoopExecSubset, ALiveMaskThatCanGainLanesDoesNot) {
    for (uint32_t gain : {0x88d86a58u /* s_or_b64 live, live, vcc */,
                          0x8ad85854u /* s_andn2_b64 live, s[84:85], live */,
                          0xbed80454u /* s_mov_b64 live, s[84:85] */}) {
        for (const auto& code : {live_mask_loop(kLiveAndn2, gain), live_mask_loop(gain, kNop)}) {
            const auto result = compile(code, 0x5039000bu);
            EXPECT_TRUE(result.module.empty()) << std::hex << gain;
            EXPECT_TRUE(rejected_with(result, "loop-exec-subset-unproved"))
                << std::hex << gain << testing::PrintToString(result.rejects);
        }
    }
}

// A loop that fills registers through M0 also covers its own bound v9 and the word v8 read behind it.
// Every lane keeps the old word or takes the moved one, so neither becomes less defined.
TEST(LoopExecSubset, AnIndexedWriteOfADefinedWordLosesNothing) {
    const auto fill = [](uint32_t set_index, uint32_t move) {
        return around_scalar_loop({
            0xbed8047eu,   // s_mov_b64 s[88:89], exec
            0x7da2126au,   // header: v_cmpx_lt_u32 vcc_lo, v9
            0xbf880004u,   // s_cbranch_execz -> exit
            set_index,
            move,
            0x806a816au,   // s_add_u32 vcc_lo, vcc_lo, 1
            0xbf82fffau,   // s_branch -> header
            0xbefe0458u,   // exit: s_mov_b64 exec, s[88:89]
        });
    };
    constexpr uint32_t index = 0xbefc036au;   // s_mov_b32 m0, vcc_lo
    constexpr uint32_t move = 0x7e048508u;   // v_movreld_b32 v2, v8
    const auto defined = compile(fill(index, move), 0x5039000cu);
    EXPECT_FALSE(defined.module.empty()) << testing::PrintToString(defined.rejects);
    const auto undefined_word = compile(fill(index, 0x7e04851eu /* v2, v30 */), 0x5039000du);
    EXPECT_TRUE(undefined_word.module.empty());
    const auto undefined_index = compile(fill(0xbefc0305u /* m0, s5 */, move), 0x5039000eu);
    EXPECT_TRUE(undefined_index.module.empty());
}

// Sonic Origins' light loop narrows its live mask and EXEC with the same test, works under EXEC, and
// then reloads EXEC from the live mask. What the body wrote is defined in every lane it reads then.
TEST(LoopExecSubset, TheSameMaskFormedTwiceIsOneMask) {
    const auto body = [](uint32_t live_and) {
        return around_scalar_loop({
            0x7d0212f0u,   // v_cmp_lt_f32 vcc, 0.5, v9
            0xbed8047eu,   // s_mov_b64 s[88:89], exec
            live_and,
            0x87fe6a7eu,   // s_and_b64 exec, exec, vcc
            0x7e3c0280u,   // v_mov_b32 v30, 0
            0xbefe0458u,   // s_mov_b64 exec, s[88:89]
            0x7d023cf0u,   // v_cmp_lt_f32 vcc, 0.5, v30
        });
    };
    const auto same =
        compile(body(0x87d86a58u /* s_and_b64 s[88:89], s[88:89], vcc */), 0x50390010u);
    EXPECT_FALSE(same.module.empty()) << testing::PrintToString(same.rejects);
    const auto wider =
        compile(body(0xbf800000u /* s_nop: the live mask keeps every lane */), 0x50390011u);
    EXPECT_TRUE(wider.module.empty());
}

// The loop's counter is assumed at the header like every carried word. Adding it to a word that is
// known in this EXEC only adds the assumption; the word stays known in this EXEC.
TEST(LoopExecSubset, ALoopCounterAddedToAWordKeepsTheLanesItIsKnownIn) {
    const auto body = [](uint32_t accumulate) {
        return around_scalar_loop({
            0x806a816au,   // s_add_u32 vcc_lo, vcc_lo, 1
            0xbf0a836au,   // s_cmp_lt_u32 vcc_lo, 3
            accumulate,
            0xbf85fffcu,   // s_cbranch_scc1 -> s_add_u32
        });
    };
    const auto counter = compile(body(0x4a10106au /* v8 += vcc_lo */), 0x50390012u);
    EXPECT_FALSE(counter.module.empty()) << testing::PrintToString(counter.rejects);
    const auto undefined = compile(body(0x4a101005u /* v8 += s5 */), 0x50390013u);
    EXPECT_TRUE(undefined.module.empty());
    EXPECT_TRUE(rejected_with(undefined, "fabricated-fresh-mask-source"))
        << testing::PrintToString(undefined.rejects);
}

// v9 is defined everywhere, so the loop assumes it everywhere; the lanes that take the narrower write
// have a proof of their own. A reader in the wider EXEC is served by the assumption, not by that one.
TEST(LoopExecSubset, ANarrowWriteDoesNotHideTheLoopWideProof) {
    const auto body = [](uint32_t restore, uint32_t narrow_write) {
        return around_scalar_loop({
            0xbed8047eu,   // s_mov_b64 s[88:89], exec
            0x806a816au,   // header: s_add_u32 vcc_lo, vcc_lo, 1
            0x7dac0e80u,   // v_cmpx_ge_u32 0, v7
            narrow_write,
            restore,
            0x4a101109u,   // v_add_nc_u32 v8, v9, v8
            0xbf0a836au,   // s_cmp_lt_u32 vcc_lo, 3
            0xbf85fff9u,   // s_cbranch_scc1 -> header
        });
    };
    constexpr uint32_t restore = 0xbefe0458u;   // s_mov_b64 exec, s[88:89]
    const auto defined = compile(body(restore, 0x4a121281u /* v9 += 1 */), 0x50390014u);
    EXPECT_FALSE(defined.module.empty()) << testing::PrintToString(defined.rejects);
    const auto undefined = compile(body(restore, 0x4a121e81u /* v9 = v15 + 1 */), 0x50390015u);
    EXPECT_TRUE(undefined.module.empty());
    EXPECT_TRUE(rejected_with(undefined, "fabricated-fresh-mask-source"))
        << testing::PrintToString(undefined.rejects);
}
