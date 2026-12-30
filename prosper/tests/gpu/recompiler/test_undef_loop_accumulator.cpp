// test_undef_loop_accumulator — compile-only unresolved-mask rejection fixture for #2790.
//
// WHAT THIS PINS TODAY: that a divergent-boolean accumulator with no reaching definition on the
// loop-entry path reaches the divergent-loop emitter and is rejected AT THE ACCUMULATOR OPERAND,
// rather than being refused earlier for unsupported control flow. That distinction decides where a
// repair belongs, and two rounds of analysis on the real shader got it wrong in both directions
// before this fixture existed.
//
// The synthetic compare has a genuine s19 writer and PS position X input in v0. Omitting either
// rejects at the compare before the accumulator; allocated register storage is not an input.
// This pins the existing reject route, not the real shader's semantics. A companion initializes
// the accumulator from EXEC and must compile the same nested body. Neither stream is executed.
//
// Selected instruction encodings also occur in Sonic Frontiers' shader
// (`0x200584ca00`, submit 138828, draw 0). The assertions below identify the rejection site;
// matching bytes alone do not prove equivalent control flow:
//
//   0xBED6047E  s_mov_b64 s[86:87], exec          the witness's pc=0280   (E := entry EXEC)
//   0x8AC47E54  s_andn2_b64 s[68:69], s[84:85], exec          pc=0328     (THE REJECT)
//   0xBEEA045C  s_mov_b64 vcc, s[92:93]                       pc=0329     (dominates the vccz)
//   0x88D4445C  s_or_b64 s[84:85], s[92:93], s[68:69]         pc=0330     (A := cond | T)
//   0xBEFE045C  s_mov_b64 exec, s[92:93]                      pc=0331
//   0x87EA5654  s_and_b64 vcc, s[84:85], s[86:87]             pc=0371     (the masked use)
//   0xBECC246A  s_and_saveexec_b64 s[76:77], vcc              pc=0373
//   0x7D0200F9,0x0686DC13  the witness's own v_cmp -> s[92:93]  pc=0325
//
// Control-flow shape taken from the witness: NESTED loops (the real one is an inner 324..369 inside
// an outer 267..525); an EXEC-governed backedge (`s_cbranch_execnz`); an empty condition region at
// each header (`s_cbranch_execz` first, which `detect_divergent_loops` requires for an execnz
// backedge); a VCC overwrite dominating the `s_cbranch_vccz`; and the post-loop mask by E before
// `s_and_saveexec_b64`.
//
// THIS IS A COMPILE-TIME REJECTION FIXTURE AND NOTHING MORE. Two limits, both load-bearing:
//
//   1. It is NOT safe to execute. The inner loop re-evaluates the same `v_cmp` inputs every
//      iteration, so its condition never changes and the loop does not terminate. A terminating
//      companion with evolving inputs and lanes that exit at different times is required before
//      any GPU-execution claim, and does not exist yet.
//   2. It does NOT reproduce the witness's CAUSE, only its reject. Here `s[84:85]` is genuinely
//      never written before the loop. On the witness it IS written, by
//      `pc=0002 s_load_dwordx8 s[80:87]` -- a wide load whose range covers the pair -- so that
//      register has a prior data definition rather than being undefined. This was missed for
//      several rounds because a `dst=sgpr:84` search cannot see a write addressed at s80.
//      Consequently the fixture's `sreg=1/0` and the witness's `sreg=1/1` have different origins:
//      here the low word is a loop placeholder and the high word absent; there both come from the
//      load.
//
// The terminal reject identifies the unresolved operand, but does not establish equivalent
// control flow or runtime semantics. This fixture and the witness have different prior definitions.
//
// KNOWN DIVERGENCE FROM THE WITNESS, recorded rather than smoothed over: the probe reports
// `sreg=1/0` here against `sreg=1/1` on the real shader. `loop_written_regs`'s SOP2 case
// (`rdna2_emit_cfg.cpp`) defaults to one word and widens only for opcodes 0x0b/0x1f/0x21, so
// `s_or_b64` (0x11) contributes the base register alone. The witness's high word comes from the
// earlier wide load. A case with both scalar words present is not exercised here.
#include "gpu/recompiler/fragment_mask_words_off.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <iterator>
#include <string>
#include <vector>

using namespace prosper::gpu;

#define CHECK(c, m) EXPECT_TRUE(c) << (m)

// pc  instruction                                     (branch targets computed, not hand-counted)
//  0  s_mov_b64  s[86:87], exec                       E := entry EXEC
//  1  s_cbranch_execz -> 16                           OUTER header, empty condition region
//  2  s_cbranch_execz -> 12                           INNER header, empty condition region
//  3  v_cmp ... -> s[92:93]                           cond  (2 dwords)
//  5  s_andn2_b64 s[68:69], s[84:85], exec            <<< the reject: s[84:85] has no definition
//  6  s_mov_b64  vcc, s[92:93]
//  7  s_or_b64   s[84:85], s[92:93], s[68:69]
//  8  s_mov_b64  exec, s[92:93]
//  9  s_cbranch_vccz -> 12
// 10  s_mov_b64  exec, s[92:93]                       EXEC writer before the backedge
// 11  s_cbranch_execnz -> 2                           INNER backedge
// 12  s_mov_b64  exec, s[86:87]
// 13  s_and_b64  vcc, s[84:85], s[86:87]              the only unmasked-looking use, masked by E
// 14  s_and_saveexec_b64 s[76:77], vcc
// 15  s_cbranch_execnz -> 1                           OUTER backedge
// 16  s_mov_b64  exec, s[86:87]                       exit
// 17  export + s_endpgm
static const uint32_t kUndefAccumulatorPs[] = {
    0xBED6047Eu, 0xBF88000Eu, 0xBF880009u, 0x7D0200F9u,
    0x0686DC13u, 0x8AC47E54u, 0xBEEA045Cu, 0x88D4445Cu,
    0xBEFE045Cu, 0xBF860002u, 0xBEFE045Cu, 0xBF89FFF6u,
    0xBEFE0456u, 0x87EA5654u, 0xBECC246Au, 0xBF89FFF1u,
    0xBEFE0456u, 0x7E0202F2u, 0x7E040280u, 0x7E0602F2u,
    0xF800180Fu, 0x03020100u, 0xBF810000u,
};

static std::vector<uint32_t> compile_fixture(uint64_t address, bool scalar = true,
                                             bool position = true, bool accumulator = false) {
    std::vector<uint32_t> code;
    if (scalar) code.push_back(0xbe930380u);   // s_mov_b32 s19, 0: the SDWA compare source
    if (accumulator) code.push_back(0xbed4047eu);   // s_mov_b64 s[84:85], exec
    code.insert(code.end(), std::begin(kUndefAccumulatorPs), std::end(kUndefAccumulatorPs));
    PixelSystemInputMapping inputs{};
    inputs.addr = inputs.ena = 1u << 8;   // genuine PS position X in v0
    return recompile_fragment(code.data(), code.size(), nullptr, position ? &inputs : nullptr,
                              UINT32_MAX, nullptr, false,
                              {RecompileDiagnosticStage::Fragment, address});
}

static uint32_t count_opcode(const std::vector<uint32_t>& spv, uint32_t opcode) {
    uint32_t count = 0;
    for (size_t i = 5; i < spv.size();) {
        const uint32_t words = spv[i] >> 16u;
        if (!words || words > spv.size() - i) break;
        if ((spv[i] & 0xffffu) == opcode) ++count;
        i += words;
    }
    return count;
}

TEST(UndefLoopAccumulator, Contract) {
    printf("== test_undef_loop_accumulator ==\n");

    const FragmentMaskWordsOff structured_only;   // the one that names the reader
    const uint64_t addr = 0xA1A1A1A1ull;
    const std::vector<uint32_t> frag = compile_fixture(addr);
    const std::string reason = last_terminal_reject_reason(addr);

    CHECK(frag.empty(), "the synthetic undefined loop accumulator rejects");

    // The load-bearing assertions. `frag.empty()` alone is satisfied by ANY malformed shader, which
    // is exactly how a fixture ends up proving nothing -- these name WHERE and WHY.
    CHECK(reason.find("mode=unresolved-operand") != std::string::npos,
          "...for the intended reason: an unresolved mask operand");
    CHECK(reason.find("pc=6") != std::string::npos,
          "...at body PC5 plus the scalar prefix: the s_andn2_b64 reading the accumulator");
    CHECK(reason.find("words=8ac47e54") != std::string::npos,
          "...on the byte-identical instruction from the real shader");
    CHECK(reason.find("src=84(k1)") != std::string::npos,
          "...naming s84 as the unresolved source");

    // CONTROL, and the reason this fixture took several attempts. A reject is worthless as evidence
    // if the shader was refused earlier for unsupported control flow -- the repair would then belong
    // somewhere else entirely. These exclude the refusals that would mean that.
    CHECK(reason.find("execnz") == std::string::npos,
          "CONTROL: NOT refused for an unclaimed s_cbranch_execnz");
    CHECK(reason.find("divloop") == std::string::npos && reason.find("backedge") == std::string::npos,
          "CONTROL: NOT refused by divergent-loop detection -- the loops were claimed, so the "
          "failure is inside a loop body and the loop-PHI machinery is present at it");
}

// The hardware loads no s[84:85] and has some value in them: with the words of masks at hand the program
// is translated with one such value, and says so (ADR 0038).
TEST(UndefLoopAccumulator, ANeverLoadedAccumulatorIsAdmittedWithAnAlarm) {
    testing::internal::CaptureStderr();
    const auto module = compile_fixture(0xa1a1a1a2ull);
    const std::string output = testing::internal::GetCapturedStderr();
    EXPECT_FALSE(module.empty()) << last_terminal_reject_reason(0xa1a1a1a2ull);
    EXPECT_NE(output.find("rule=arbitrary-placeholder-admitted program=0xa1a1a1a2"),
              std::string::npos);
}

TEST(UndefLoopAccumulator, InitializedAccumulatorCompiles) {
    constexpr uint64_t address = 0xa1a1a102ull;
    const auto spv = compile_fixture(address, true, true, true);
    ASSERT_FALSE(spv.empty()) << last_terminal_reject_reason(address);
    EXPECT_GE(count_opcode(spv, 246u), 2u) << "both nested loops retain OpLoopMerge";
}

static void expect_compare_refusal(uint64_t address, bool scalar, bool position) {
    EXPECT_TRUE(compile_fixture(address, scalar, position).empty());
    const auto reason = last_terminal_reject_reason(address);
    EXPECT_NE(reason.find("reason=fabricated-fresh-mask-source"), std::string::npos) << reason;
    const auto site = std::string("pc=") + (scalar ? "4" : "3") + " words=7d0200f9,0686dc13";
    EXPECT_NE(reason.find(site), std::string::npos) << reason;
}

TEST(UndefLoopAccumulator, MissingScalarRefusesAtCompare) {
    expect_compare_refusal(0xa1a1a103ull, false, true);
}

TEST(UndefLoopAccumulator, MissingPositionRefusesAtCompare) {
    expect_compare_refusal(0xa1a1a104ull, true, false);
}

TEST(UndefLoopAccumulator, OriginalMissingInputsRefuseAtCompare) {
    expect_compare_refusal(0xa1a1a105ull, false, false);
}
