// test_readfirstlane_uniformity — a value prosper models as LANE-LOCAL must not satisfy the
// wave-uniformity proof that lets a fragment scalar branch skip its wave vote.
//
// Why this exists (#3596). `s_cbranch_vccz` is a SCALAR branch: the condition is whether the whole
// wave's VCC mask is zero. prosper votes for it with `OpGroupNonUniformAny` unless it can prove VCC is
// identical in every lane, in which case `any(P)` is `P` and the vote is pure cost.
//
// That proof asked "are both compare operands scalar-register sourced?" — and `v_readfirstlane_b32`
// writes an SGPR while producing THIS lane's value. prosper says so in place: its lowering is annotated
// SPECULATIVE(confidence: med) precisely because the per-lane scalar model has no cross-lane reduction.
// So a VCC derived from a readfirstlane result passed the proof, the vote was skipped, and the branch
// took the invocation's own bit — wrong pixels, no reject, no diagnostic. That is the exact defect the
// wave-vote work exists to prevent, reappearing through the escape meant to optimise it.
//
// The fix taints the SSA VALUE rather than the register, so it survives scalar copies (`s_mov_b32`
// lowers as `d = a`) and clears itself on overwrite.
//
// #3607 EXTENDS THIS to a second proof site. The taint above lives on an SSA value inside the
// emitter, so it is invisible to the CFG stage, which runs earlier and judged the same question from
// `kind == SGPR` alone. The final section covers that predicate directly.
//
// WHAT THIS TEST DOES NOT CLAIM. It does not establish that the proof is now sound in general — see
// the residual recorded in #3596. It establishes that the one demonstrated counterexample no longer
// passes, and it is built as a PAIR so it cannot pass by the escape simply never firing.
#include "fixtures/dispatcher_route.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <gtest/gtest.h>
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "shader_fuzz/target.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

using namespace prosper::gpu;

static int fails = 0;
#define CHECK(c, m) EXPECT_TRUE(c) << (m)

static uint32_t count_opcode(const std::vector<uint32_t>& spv, uint32_t opcode) {
    if (spv.size() < 5) return 0;
    uint32_t n = 0;
    for (size_t i = 5; i < spv.size();) {
        const uint32_t wc = spv[i] >> 16u;
        if (wc == 0 || i + wc > spv.size()) break;
        if ((spv[i] & 0xffffu) == opcode) ++n;
        i += wc;
    }
    return n;
}

constexpr uint32_t kOpGroupNonUniformAny = 335;
constexpr uint32_t kOpGroupNonUniformBallot = 339, kOpGroupNonUniformShuffle = 345;

// The same chain (readfirstlane, scalar copy, compare, VCC branch) against the model of a 64-lane wave.
// The lanes disagree about the word that is read, and with 8 about what the comparison says of it.
static bool first_lane_copy_decides_the_branch() {
    using namespace prosper::shader_fuzz;
    for (const char* compared : {"0", "8", "64"}) {
        const std::string text = std::string("v_readfirstlane_b32 s22, v0\n"
                                             "s_mov_b32 s23, s22\n"
                                             "v_mov_b32_e32 v3, 1\n"
                                             "s_mov_b32 s24, ") +
                                 compared +
                                 "\n"
                                 "v_cmp_lt_u32_e64 vcc, s23, s24\n"
                                 "s_cbranch_vccz L0\n"
                                 "v_add_nc_u32_e32 v3, s23, v0\n"
                                 "L0:\n";
        std::string error;
        const auto body = parse(text, error);
        EXPECT_TRUE(body) << error;
        const Outcome out = Harness{}.run(body.value_or(Program{}), Target::Pixel64);
        EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << out.detail;
        if (out.verdict != Verdict::Pass) return false;
    }
    return true;
}

static std::vector<uint32_t> compile_fixture(const uint32_t* code, size_t dwords,
                                             bool scalar = true, bool position = true,
                                             uint64_t program = 0) {
    // Preserve every original producer/CFG word and define the common s4 branch input first.
    // The READFIRSTLANE and export operands consume genuine PS position X/Y in v0/v1.
    std::vector<uint32_t> complete;
    if (scalar) complete.push_back(0xbe840380u);   // s_mov_b32 s4, 0
    complete.insert(complete.end(), code, code + dwords);
    PixelSystemInputMapping inputs{};
    inputs.addr = inputs.ena = (1u << 8) | (1u << 9);
    static uint64_t next_program = 0x49921000ull;
    if (!program) program = ++next_program;
    return recompile_fragment(complete.data(), complete.size(), nullptr,
                              position ? &inputs : nullptr, UINT32_MAX, nullptr, false,
                              {RecompileDiagnosticStage::Fragment, program});
}

TEST(ReadfirstlaneUniformity, Contract) {
    printf("== test_readfirstlane_uniformity ==\n");

    // An irreducible fragment CFG -- pc1 branches INTO the region the back-edge closes, giving it two
    // entries -- so the narrow structurizer rejects and the program routes to the CFG dispatcher, which
    // is where the escape lives. Four branches, because the graphics dispatcher entry requires more
    // than two.
    //
    // EXEC is restored before the compare (`s_mov_b64 exec, -1`), because the live uniformity marker is
    // only set for a compare that ran with EXEC not narrowed, and a dispatch case always ENTERS
    // narrowed. Without that instruction neither variant below would fire the escape and the pair would
    // compare nothing.
    //
    // The two programs differ in ONE instruction: how `s0` is produced.
    auto build = [](uint32_t producer_lo, uint32_t producer_hi, bool two_dword) {
        std::vector<uint32_t> k;
        k.push_back(producer_lo);                       // pc0  s0 = <producer>
        if (two_dword) k.push_back(producer_hi);
        k.push_back(0xBE810380u);                       //      s_mov_b32 s1, 0
        k.push_back(0xBEFE04C1u);                       //      s_mov_b64 exec, -1
        k.push_back(0xD4C2006Au); k.push_back(0x00000200u);  // v_cmp_eq_u32_e64 vcc, s0, s1
        k.push_back(0xBF860004u);                       //      s_cbranch_vccz -> +4
        k.push_back(0xBF068004u);                       //      s_cmp_eq_u32 s4, 0
        k.push_back(0xBF840004u);                       //      s_cbranch_scc0 -> +4
        k.push_back(0xBE800385u);                       //      s_mov_b32 s0, 5
        k.push_back(0xBF820002u);                       //      s_branch -> +2
        k.push_back(0xBE800387u);                       //      s_mov_b32 s0, 7
        k.push_back(0xBF82FFFAu);                       //      s_branch back-edge
        k.push_back(0x7E0202F2u); k.push_back(0x7E040280u); k.push_back(0x7E0602F2u);
        k.push_back(0xF800180Fu); k.push_back(0x03020100u); k.push_back(0xBF810000u);
        return k;
    };

    // CONTROL: `s0` is an immediate. Genuinely wave-uniform, so the escape SHOULD fire.
    const std::vector<uint32_t> imm = build(0xBE800380u, 0u, false);   // s_mov_b32 s0, 0
    // THE CASE: `s0` comes from v_readfirstlane_b32 s0, v0 -- lane-local under prosper's model.
    const std::vector<uint32_t> rfl = build(0x7E000501u, 0u, false);   // v_readfirstlane_b32 s0, v0

    const std::vector<uint32_t> spv_imm = compile_fixture(imm.data(), imm.size());
    const std::vector<uint32_t> spv_rfl = compile_fixture(rfl.data(), rfl.size());

    CHECK(!spv_imm.empty() && !spv_rfl.empty(), "both variants recompile");
    if (spv_imm.empty() || spv_rfl.empty()) { printf("== FAIL: %d ==\n", fails + 1); FAIL() << "legacy early exit"; }

    constexpr uint64_t missing_scalar = 0x49921f01ull;
    CHECK(compile_fixture(imm.data(), imm.size(), false, true, missing_scalar).empty(),
          "an absent s4 cannot borrow allocated zero");
    CHECK(last_terminal_reject_reason(missing_scalar).find("pc=7 reason=poisoned-scc") !=
              std::string::npos,
          "missing s4 refuses at the original scalar branch");
    constexpr uint64_t missing_position = 0x49921f02ull;
    CHECK(compile_fixture(rfl.data(), rfl.size(), true, false, missing_position).empty(),
          "an absent position cannot supply the READFIRSTLANE result");
    CHECK(last_terminal_reject_reason(missing_position)
                  .find("mode=unresolved-operand pc=4 words=d4c2006a,00000200") !=
              std::string::npos,
          "the absent READFIRSTLANE source refuses at its actual dependent compare");

    // CONTROLS FIRST. If either program failed to reach the dispatcher, the comparison below would be
    // about routing rather than about the uniformity proof.
    CHECK(prosper::test::uses_dispatcher(spv_imm) && prosper::test::uses_dispatcher(spv_rfl),
          "CONTROL: both variants lower through the CFG dispatcher");
    CHECK(count_opcode(spv_imm, kOpGroupNonUniformAny) == 0,
          "CONTROL: the immediate-sourced compare IS wave-uniform, so the escape fires and no vote "
          "is emitted -- without this the arm below could pass on a build that never escapes");

    CHECK(count_opcode(spv_rfl, kOpGroupNonUniformAny) >= 1,
          "#3596: a VCC derived from v_readfirstlane_b32 does NOT satisfy the proof, so the wave vote "
          "is emitted rather than the branch taking this invocation's own bit");
    CHECK(fragment_spirv_required_subgroup_size(spv_rfl) == 64u,
          "#3596: ...and the module declares the exact subgroup that vote needs");

    // The pair is the discriminator: the two programs differ in exactly one instruction, and they
    // disagree about the vote. Either arm alone could be satisfied by a build that always votes or one
    // that never does.
    CHECK(count_opcode(spv_rfl, kOpGroupNonUniformAny) >
              count_opcode(spv_imm, kOpGroupNonUniformAny),
          "#3596: the two differ ONLY in how s0 is produced, and they disagree about the vote -- so "
          "this pair tests the uniformity proof rather than the routing");

    // The taint must survive a scalar COPY, because it is keyed on the SSA value and `s_mov_b32`
    // lowers as `d = a`. Same program with the readfirstlane result laundered through s2.
    {
        std::vector<uint32_t> via_copy;
        via_copy.push_back(0x7E040501u);            // v_readfirstlane_b32 s2, v0
        via_copy.push_back(0xBE800302u);            // s_mov_b32 s0, s2      <- launder
        const std::vector<uint32_t> tail = build(0xBF800000u, 0u, false);  // s_nop as the producer slot
        via_copy.insert(via_copy.end(), tail.begin() + 1, tail.end());
        const std::vector<uint32_t> spv_copy = compile_fixture(via_copy.data(), via_copy.size());
        CHECK(!spv_copy.empty() && prosper::test::uses_dispatcher(spv_copy),
              "CONTROL: the laundered variant also recompiles and reaches the dispatcher");
        // The taint is on a value one lane computed. This read takes the first active lane's word, which
        // is one value for the wave, so the copy is uniform and the branch is right without a vote.
        // An own-lane read here would need the vote, so one of the two has to be there.
        CHECK(count_opcode(spv_copy, kOpGroupNonUniformShuffle) >= 1 &&
                  count_opcode(spv_copy, kOpGroupNonUniformBallot) >= 1,
              "the read is the first active lane's, not this lane's own");
        CHECK(first_lane_copy_decides_the_branch(),
              "the branch on the copied word goes the first active lane's way in every lane");
    }

    // Two controls for the laundering arm, because "it voted" is not by itself evidence that the
    // READFIRSTLANE caused the vote -- a longer program, or an extra scalar move, could in principle
    // do it. Both of these are the laundering shape MINUS the thing under test, and both must escape.
    {
        // (a) the same two-instruction launder with a CLEAN source: no readfirstlane anywhere.
        std::vector<uint32_t> clean_launder;
        clean_launder.push_back(0xBE820380u);       // s_mov_b32 s2, 0
        clean_launder.push_back(0xBE800302u);       // s_mov_b32 s0, s2     <- same launder shape
        const std::vector<uint32_t> tail_a = build(0xBF800000u, 0u, false);
        clean_launder.insert(clean_launder.end(), tail_a.begin() + 1, tail_a.end());
        const std::vector<uint32_t> spv_a =
            compile_fixture(clean_launder.data(), clean_launder.size());
        CHECK(!spv_a.empty() && prosper::test::uses_dispatcher(spv_a),
              "CONTROL: the clean two-move launder recompiles and reaches the dispatcher");
        CHECK(count_opcode(spv_a, kOpGroupNonUniformAny) == 0,
              "CONTROL: laundering a CLEAN scalar through the same two moves still escapes -- so the "
              "vote in the arm above is caused by the readfirstlane, not by the launder shape");

        // (b) readfirstlane PRESENT but not feeding the compare. Its result goes to s2 and is never
        //     read; the compare still sources the immediate-defined s0.
        std::vector<uint32_t> unused_rfl;
        unused_rfl.push_back(0x7E040501u);          // v_readfirstlane_b32 s2, v0   (result unused)
        unused_rfl.push_back(0xBE800380u);          // s_mov_b32 s0, 0
        const std::vector<uint32_t> tail_b = build(0xBF800000u, 0u, false);
        unused_rfl.insert(unused_rfl.end(), tail_b.begin() + 1, tail_b.end());
        const std::vector<uint32_t> spv_b = compile_fixture(unused_rfl.data(), unused_rfl.size());
        CHECK(!spv_b.empty() && prosper::test::uses_dispatcher(spv_b),
              "CONTROL: the unused-readfirstlane variant recompiles and reaches the dispatcher");
        CHECK(count_opcode(spv_b, kOpGroupNonUniformAny) == 0,
              "CONTROL: a readfirstlane whose result never reaches the compare does NOT suppress the "
              "escape -- the taint follows the VALUE into the compare, it is not a program-wide flag");
    }

    // ------------------------------------------------------------------------------------------
    // #3607 -- the SAME defect at a SECOND proof site, which the fix above does not reach.
    //
    // #3596 tainted the SSA value inside the emitter, so `scalar_data_operand` refuses it. But the
    // CFG stage runs BEFORE emission and has no SSA values at all: `vcc_exit_is_wave_uniform` in
    // rdna2_cfg_support.hpp judged a compare operand uniform on the strength of `kind == SGPR`
    // alone. That predicate decides whether a divergent loop's exit is wave-uniform, which changes
    // how the whole loop is lowered -- so the same lane-local value that #3596 stopped at the
    // emitter still satisfied this one.
    //
    // This calls the predicate DIRECTLY rather than inspecting a recompiled module: the two ways
    // the answer shows up in emitted SPIR-V (a real loop vs. dispatcher emulation) also differ for
    // a dozen unrelated reasons, so a module-level assertion here would pass or fail for reasons
    // that have nothing to do with the operand's provenance.
    {
        // pc0 v_mov_b32 v2, 0        -- a provably uniform VGPR, so the compare's OTHER operand
        //                               cannot be what decides the verdict
        // pc1 <producer of s0>       -- the single instruction the pair differs in
        // pc2 v_cmp_eq_u32_e32 vcc, s0, v2
        // pc3 s_cbranch_vccnz
        // pc4 s_endpgm
        auto build_cfg = [](uint32_t producer) {
            return std::vector<uint32_t>{0x7E040280u, producer, 0x7D840400u, 0xBF870004u,
                                         0xBF810000u};
        };
        const std::vector<uint32_t> u_imm = build_cfg(0xBE800380u);   // s_mov_b32 s0, 0
        const std::vector<uint32_t> u_rfl = build_cfg(0x7E000501u);   // v_readfirstlane_b32 s0, ...

        std::vector<Rdna2Inst> ins_imm, ins_rfl;
        rdna2_walk(u_imm.data(), u_imm.size(), ins_imm);
        rdna2_walk(u_rfl.data(), u_rfl.size(), ins_rfl);

        // FIXTURE CONTROLS. Every arm below is meaningless if these words did not decode to the
        // instructions the comments claim -- a mis-encoded compare would simply never be found by
        // the backward walk, and the predicate would return false for a reason unrelated to #3607.
        CHECK(ins_imm.size() >= 4 && ins_rfl.size() >= 4, "CONTROL: both CFG fixtures decode");
        if (ins_imm.size() >= 4 && ins_rfl.size() >= 4) {
            CHECK(ins_imm[2].fmt == Rdna2Format::VOPC && ins_rfl[2].fmt == Rdna2Format::VOPC,
                  "CONTROL: the compare really encodes as VOPC -- the backward walk accepts no "
                  "other format, so a VOP3 e64 form here would test nothing");
            CHECK(ins_rfl[1].fmt == Rdna2Format::VOP1 && ins_rfl[1].opcode == 0x02u,
                  "CONTROL: the producer really is v_readfirstlane_b32");
            CHECK(ins_rfl[1].dst.value == ins_rfl[2].src[0].value &&
                      ins_rfl[2].src[0].kind == OperandKind::SGPR,
                  "CONTROL: it writes exactly the SGPR the compare reads -- the guard keys on the "
                  "register number, so an off-by-one fixture would silently test nothing");
            CHECK(ins_imm[1].dst.value == ins_imm[2].src[0].value,
                  "CONTROL: the immediate variant defines that same register");

            const uint32_t branch_pc = ins_imm[3].pc;
            CHECK(vcc_exit_is_wave_uniform(ins_imm, branch_pc),
                  "CONTROL: with s0 defined by an immediate the exit IS provably wave-uniform -- "
                  "without this the arm below could pass on a predicate that refuses everything");
            CHECK(!vcc_exit_is_wave_uniform(ins_rfl, ins_rfl[3].pc),
                  "#3607: an exit compare reading an SGPR that v_readfirstlane_b32 wrote is NOT "
                  "accepted as wave-uniform");
        }

        // VCC_LO IS NOT AN `SGPR` OPERAND, and screening only `SGPR` left this hole wide open.
        // `decode_src_field` maps 0..105 to SGPR and sends 106/107 (VCC_LO/HI) to `Special`, so
        // `v_readfirstlane_b32 s106, v1` writes VCC_LO and a compare reading it used to satisfy the
        // proof through the branch that asserted VCC halves "broadcast one wave value".
        {
            const std::vector<uint32_t> u_vcc = {
                0x7E040280u,              // pc0 v_mov_b32 v2, 0
                0x7ED40501u,              // pc1 v_readfirstlane_b32 s106, v1   (s106 = VCC_LO)
                0x7D84046Au,              // pc2 v_cmp_eq_u32_e32 vcc, s106, v2
                0xBF870004u,              // pc3 s_cbranch_vccnz
                0xBF810000u,              // pc4 s_endpgm
            };
            std::vector<Rdna2Inst> ins_vcc;
            rdna2_walk(u_vcc.data(), u_vcc.size(), ins_vcc);
            CHECK(ins_vcc.size() >= 4, "CONTROL: the VCC fixture decodes");
            if (ins_vcc.size() >= 4) {
                CHECK(ins_vcc[1].fmt == Rdna2Format::VOP1 && ins_vcc[1].opcode == 0x02u &&
                          ins_vcc[1].dst.value == 106,
                      "CONTROL: the producer really is v_readfirstlane_b32 writing register 106");
                CHECK(ins_vcc[2].src[0].kind == OperandKind::Special &&
                          ins_vcc[2].src[0].value == 106,
                      "CONTROL: and the compare really reads it as a SPECIAL operand, not an SGPR -- "
                      "which is the whole reason an SGPR-only screen missed it");
                CHECK(!vcc_exit_is_wave_uniform(ins_vcc, ins_vcc[3].pc),
                      "#3607: a readfirstlane-written VCC_LO is refused too, not just an SGPR");
            }
        }
    }

    EXPECT_EQ(fails, 0);
}

// A read under a mask that may be empty takes lane 0, which may be a helper lane whose word nothing
// defined. The value is then no number to make a mask from. Under the entry mask there is always a lane.
TEST(ReadfirstlaneUniformity, AReadThatMayFindNoLaneIsNotADefinedNumber) {
    using namespace prosper::shader_fuzz;
    const auto run = [](const std::string& narrow) {
        std::string error;
        const auto body = parse("s_mov_b64 s[18:19], exec\n" + narrow +
                                    "v_readfirstlane_b32 s22, v0\n"
                                    "s_mov_b64 exec, s[18:19]\n"
                                    "v_cmp_lt_u32_e64 vcc, s22, 8\n"
                                    "v_cndmask_b32_e32 v3, 1, v0, vcc\n",
                                error);
        EXPECT_TRUE(body) << error;
        return Harness{}.run(body.value_or(Program{}), Target::Pixel64);
    };
    EXPECT_EQ(name(run("").verdict), name(Verdict::Pass));
    const Outcome out = run("v_cmp_lt_u32_e64 s[16:17], 7, v0\n"
                            "s_and_b64 exec, s[18:19], s[16:17]\n");
    EXPECT_EQ(name(out.verdict), name(Verdict::Refused)) << out.detail;
    EXPECT_NE(out.detail.find("fabricated-fresh-mask-source"), std::string::npos) << out.detail;
}
