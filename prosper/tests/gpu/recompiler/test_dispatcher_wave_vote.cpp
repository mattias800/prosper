// test_dispatcher_wave_vote — the CFG dispatcher must lower a fragment exec/vcc branch as a WAVE
// VOTE, the same way the structured route already does.
//
// Why this exists (#3573). `s_cbranch_execz` / `execnz` / `vccz` / `vccnz` are SCALAR branches: the
// condition is a property of the whole wave — is the 64-bit EXEC/VCC mask zero — not of the current
// lane's own bit. prosper knows this and implements three separate exact-wave reductions for it. The
// CFG dispatcher used none of them for graphics stages and branched on the invocation's own bit.
//
// The sharpest form of the defect is not the absolute claim but the INCONSISTENCY: the SAME fragment
// shader was lowered two different ways depending on which route its CFG happened to take — a wave
// vote when `detect_forward_ifs` structured it, a lane-local bit when it fell through to the
// dispatcher. Two lowerings of one instruction means one of them is wrong independent of any argument
// about which, and that is what these arms pin.
//
// Why it matters beyond tidiness is recorded rather than speculated: a guard-only predicate was
// falsified on DOLL's FXAA (#273), and `RECOMPILER_REMAINING.md` § Ruled out carries four rejected
// attempts at relaxing the fragment wave64 vote. A scalar written inside a branch-guarded block is
// observable by the whole wave on hardware and by only the entering invocations under a lane-local
// branch.
//
// The VERTEX stage is deliberately NOT covered here and still takes the lane bit — see the comment at
// the dispatcher's graphics arm. None of the three existing reductions can serve it: two are
// compute-only (workgroup barriers / a compute-only gate) and the third pins a fragment-stage backend
// contract. That gap is real and is left open on #3573.
#include "fixtures/dispatcher_route.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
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

static std::vector<uint32_t> compile_fixture(const uint32_t* code, size_t dwords,
                                             bool scalar = true, bool position = true,
                                             uint64_t program = 0) {
    // Array PCs below describe the unchanged body. A common prefix defines its s4 branch input;
    // genuine PS position X/Y supply v0/v1 without a fabricated register-storage zero.
    std::vector<uint32_t> complete;
    if (scalar) complete.push_back(0xbe840380u);   // s_mov_b32 s4, 0
    complete.insert(complete.end(), code, code + dwords);
    PixelSystemInputMapping inputs{};
    inputs.addr = inputs.ena = (1u << 8) | (1u << 9);
    static uint64_t next_program = 0x49920000ull;
    if (!program) program = ++next_program;
    return recompile_fragment(complete.data(), complete.size(), nullptr,
                              position ? &inputs : nullptr, UINT32_MAX, nullptr, false,
                              {RecompileDiagnosticStage::Fragment, program});
}

TEST(DispatcherWaveVote, Contract) {
    printf("== test_dispatcher_wave_vote ==\n");

    // A fragment CFG the narrow structurizer rejects, which is what routes a GRAPHICS stage to the
    // dispatcher. The entry condition is `complex_graphics_cfg && cf_rejected`, where
    // complex_graphics_cfg needs MORE THAN TWO branches -- so a simple forward if, or even a single
    // loop, is structured instead and never reaches the arm under test.
    //
    // Shape: an irreducible region. pc1 jumps INTO the middle of the region that pc7's back-edge
    // closes, so the region has two entries and no structurizer can nest it.
    //
    //   pc0  v_cmp_le_u32 vcc, 0, v0        varying operand: the conservative route votes
    //   pc1  s_cbranch_vccz  -> pc6         THE INSTRUCTION UNDER TEST (scalar branch on VCC)
    //   pc2  s_cmp_eq_u32 s4, 0             back-edge target
    //   pc3  s_cbranch_scc0  -> pc8
    //   pc4  s_mov_b32 s0, 5
    //   pc5  s_branch        -> pc8
    //   pc6  s_mov_b32 s0, 7                entered from OUTSIDE the back-edge region
    //   pc7  s_branch        -> pc2         back-edge
    //   pc8  export, endpgm
    const uint32_t irreducible_vccz_ps[] = {
        0x7D860080u,              // pc0  v_cmp_le_u32 vcc, 0, v0
        0xBF860004u,              // pc1  s_cbranch_vccz -> pc6
        0xBF068004u,              // pc2  s_cmp_eq_u32 s4, 0
        0xBF840004u,              // pc3  s_cbranch_scc0 -> pc8
        0xBE800385u,              // pc4  s_mov_b32 s0, 5
        0xBF820002u,              // pc5  s_branch -> pc8
        0xBE800387u,              // pc6  s_mov_b32 s0, 7
        0xBF82FFFAu,              // pc7  s_branch -> pc2   (back-edge)
        0x7E0202F2u, 0x7E040280u, 0x7E0602F2u,
        0xF800180Fu, 0x03020100u, 0xBF810000u,
    };

    const std::vector<uint32_t> frag =
        compile_fixture(irreducible_vccz_ps, std::size(irreducible_vccz_ps));
    CHECK(!frag.empty(), "the irreducible vccz fragment recompiles");
    if (frag.empty()) { printf("== FAIL: %d ==\n", fails + 1); FAIL() << "legacy early exit"; }

    constexpr uint64_t missing_scalar = 0x49920f01ull;
    CHECK(compile_fixture(irreducible_vccz_ps, std::size(irreducible_vccz_ps), false, true,
                          missing_scalar)
              .empty(),
          "an absent s4 cannot borrow allocated zero");
    CHECK(last_terminal_reject_reason(missing_scalar).find("pc=3 reason=poisoned-scc") !=
              std::string::npos,
          "missing s4 refuses at the original scalar branch");
    constexpr uint64_t missing_position = 0x49920f02ull;
    CHECK(compile_fixture(irreducible_vccz_ps, std::size(irreducible_vccz_ps), true, false,
                          missing_position)
              .empty(),
          "an absent position cannot borrow allocated zero");
    CHECK(last_terminal_reject_reason(missing_position)
                  .find("mode=unresolved-operand pc=1 words=7d860080") != std::string::npos,
          "missing v0 refuses at the original VCC compare, after the scalar prefix");

    // THE CONTROL, and it is load-bearing. If this program did not actually take the dispatcher
    // route, the arm below would be asserting something about the structurizer instead -- which
    // already voted, and would pass while proving nothing about the change.
    CHECK(prosper::test::uses_dispatcher(frag),
          "CONTROL: this program lowered through the CFG DISPATCHER (the module names a region), "
          "so the arm below is about the dispatcher and not the structurizer");

    CHECK(count_opcode(frag, kOpGroupNonUniformAny) >= 1,
          "#3573: the dispatcher lowers a FRAGMENT vcc branch as a wave vote "
          "(OpGroupNonUniformAny), not as this invocation's own EXEC bit");

    // The vote is only exact when the subgroup IS the guest wave, so taking it obliges the module to
    // declare the width it needs. Without this the emitted vote could be over a narrower subgroup --
    // a wrong answer with no reject, which is worse than the lane-local form it replaces.
    CHECK(fragment_spirv_required_subgroup_size(frag) == 64u,
          "#3573: ...and the module declares the exact 64-lane subgroup that vote requires, "
          "so the backend enforces it or skips the draw rather than voting over half a wave");

    // --- The wave-uniformity escape --------------------------------------------------------------
    // `any(P)` is `P` when P does not vary, so a vote over a provably wave-uniform VCC is pure cost --
    // and the cost is real: the vote pins an exact 64-lane subgroup, and a device that cannot honour
    // that SKIPS THE DRAW. The escape must therefore fire when it legitimately can.
    //
    // It is guarded by a static scan of the instruction stream AND by `emit_alu`'s live marker, which
    // is only set for a compare that ran with EXEC not narrowed. RDNA2 ISA 3.9 defines a compare as
    // `VCC[n] = EXEC[n] & (test passed)`, so under a narrowed EXEC the result is `P ? EXEC : 0` -- it
    // takes EXEC's shape and is not wave-uniform even when P is. The static half alone would be
    // unsound.
    //
    // This used to say the escape "needs BOTH halves of prosper's proof", which overstates it (#3595).
    // On the operands they BOTH judge, the live marker is the stronger test, so the scan is a redundant
    // narrowing there rather than a soundness requirement. What the scan adds is a question the marker
    // cannot ask at all: the marker describes whichever compare last EXECUTED, while the scan asks
    // whether the instruction stream lets us identify that compare in the first place. The third arm
    // below is built on exactly that gap.
    //
    // WHAT MAKES THESE TWO ARMS DISCRIMINATE, and the reason the first draft of this test did not:
    // `load_state` stamps `exec_narrowed = true` at case ENTRY, so a case that never restores EXEC
    // keeps voting no matter how uniform its compare is. The two programs below are IDENTICAL except
    // that the second restores EXEC with `s_mov_b64 exec, -1` before the compare -- the ordinary
    // restore after a divergent region. An arm that only asserted "a vote happened" could not tell the
    // escape's presence from its absence, because on the un-restored program it never fires either way.
    {
        // Narrowed EXEC at case entry, never restored -> the marker is withheld -> vote, and pinned.
        const uint32_t narrowed_entry_ps[] = {
            0xBE800380u,              // pc0  s_mov_b32 s0, 0
            0xBE810380u,              // pc1  s_mov_b32 s1, 0
            0xD4C2006Au, 0x00000200u, // pc2  v_cmp_eq_u32_e64 vcc, s0, s1
            0xBF860004u,              // pc4  s_cbranch_vccz -> pc9
            0xBF068004u,              // pc5  s_cmp_eq_u32 s4, 0
            0xBF840004u,              // pc6  s_cbranch_scc0 -> pc11
            0xBE800385u,              // pc7  s_mov_b32 s0, 5
            0xBF820002u,              // pc8  s_branch -> pc11
            0xBE800387u,              // pc9  s_mov_b32 s0, 7
            0xBF82FFFAu,              // pc10 s_branch -> pc5   (back-edge)
            0x7E0202F2u, 0x7E040280u, 0x7E0602F2u,
            0xF800180Fu, 0x03020100u, 0xBF810000u,
        };
        // The same program with EXEC restored before the compare. `s_mov_b64 exec, -1` clears
        // `exec_narrowed`, so the compare's result is the bare predicate and the marker is set.
        const uint32_t exec_restored_ps[] = {
            0xBE800380u,              // pc0  s_mov_b32 s0, 0
            0xBE810380u,              // pc1  s_mov_b32 s1, 0
            0xBEFE04C1u,              // pc2  s_mov_b64 exec, -1     <- the only difference
            0xD4C2006Au, 0x00000200u, // pc3  v_cmp_eq_u32_e64 vcc, s0, s1
            0xBF860004u,              // pc5  s_cbranch_vccz -> pc10
            0xBF068004u,              // pc6  s_cmp_eq_u32 s4, 0
            0xBF840004u,              // pc7  s_cbranch_scc0 -> pc12
            0xBE800385u,              // pc8  s_mov_b32 s0, 5
            0xBF820002u,              // pc9  s_branch -> pc12
            0xBE800387u,              // pc10 s_mov_b32 s0, 7
            0xBF82FFFAu,              // pc11 s_branch -> pc6   (back-edge)
            0x7E0202F2u, 0x7E040280u, 0x7E0602F2u,
            0xF800180Fu, 0x03020100u, 0xBF810000u,
        };

        const std::vector<uint32_t> narrowed =
            compile_fixture(narrowed_entry_ps, std::size(narrowed_entry_ps));
        const std::vector<uint32_t> restored =
            compile_fixture(exec_restored_ps, std::size(exec_restored_ps));
        CHECK(!narrowed.empty() && !restored.empty(),
              "both wave-uniform variants recompile");

        if (!narrowed.empty() && !restored.empty()) {
            // CONTROLS: both must reach the dispatcher, or the comparison is about routing rather
            // than about the escape.
            CHECK(prosper::test::uses_dispatcher(narrowed) &&
                      prosper::test::uses_dispatcher(restored),
                  "CONTROL: both variants lower through the CFG dispatcher");
            CHECK(fragment_vcc_branch_is_wave_uniform_for_test(
                      exec_restored_ps, std::size(exec_restored_ps), 5),
                  "CONTROL: the STATIC half accepts the restored variant's compare, so any difference "
                  "below comes from the LIVE marker and not from the scan");

            CHECK(count_opcode(narrowed, kOpGroupNonUniformAny) >= 1,
                  "#3573: a case that never restores EXEC still votes -- under a narrowed EXEC the "
                  "compare yields P ? EXEC : 0, which is not wave-uniform even when P is");
            CHECK(count_opcode(restored, kOpGroupNonUniformAny) == 0,
                  "#3573: restoring EXEC before the compare makes VCC provably wave-uniform, and the "
                  "escape then skips the vote entirely");
            CHECK(fragment_spirv_required_subgroup_size(restored) != 64u,
                  "#3573: ...so that shader is NOT pinned to an exact 64-lane subgroup, which is the "
                  "whole point -- a pinned shader can have its draw skipped by the backend");
            // The pair is the discriminator. Without this, either arm alone could be satisfied by a
            // build that always votes or one that never does.
            CHECK(count_opcode(narrowed, kOpGroupNonUniformAny) >
                      count_opcode(restored, kOpGroupNonUniformAny),
                  "#3573: the two variants differ ONLY in the EXEC restore, and they disagree about "
                  "the vote -- so this pair detects the escape rather than the routing");
        }
    }

    // --- #3595: an arm for the STATIC SCAN conjunct, isolated from the live marker ----------------
    // `vcc_exit_is_wave_uniform(ins, terminator->pc)` could be deleted with the whole suite staying
    // green. The two arms above cannot see it: they vary EXEC, which moves the LIVE MARKER, and on
    // the operands both tests judge the marker is the stronger one -- so it fails first and the scan
    // never decides anything.
    //
    // To reach the scan alone, vary something the marker cannot see. The scan walks BACKWARD from the
    // branch for the nearest VOPC and reasons about ITS operands -- and it takes that VOPC whatever
    // scalar destination it wrote. A `v_cmp_*_e64` with an ordinary SGPR destination is therefore
    // picked up as "the compare that set VCC" while writing no VCC at all.
    //
    // That is what this program does: the real uniform compare still sets VCC and the marker, and a
    // decoy compare into s10 sits between it and the branch. The emitter's VCC state is untouched, so
    // `state.vcc != 0` and `state.vcc == state.vcc_wave_uniform` both still hold -- and only the scan
    // can refuse. It refuses because the decoy's operands are plain VGPRs with no uniform writer.
    //
    // The behaviour being pinned is that the escape FAILS CLOSED when the stream does not let prosper
    // identify VCC's producer: it votes. That is conservative rather than precise -- a scan that
    // skipped non-VCC destinations could still escape here -- and the arm is written to pin the safe
    // direction, not to bless the imprecision.
    {
        const uint32_t decoy_sdst_cmp_ps[] = {
            0xBE800380u,              // pc0  s_mov_b32 s0, 0
            0xBE810380u,              // pc1  s_mov_b32 s1, 0
            0xBEFE04C1u,              // pc2  s_mov_b64 exec, -1
            0xD4C2006Au, 0x00000200u, // pc3  v_cmp_eq_u32_e64 vcc, s0, s1   <- sets VCC + the marker
            0xD4C2000Au, 0x00020300u, // pc5  v_cmp_eq_u32_e64 s10, v0, v1   <- decoy: writes s10, NOT vcc
            0xBF860004u,              // pc7  s_cbranch_vccz -> pc12
            0xBF068004u,              // pc8  s_cmp_eq_u32 s4, 0
            0xBF840004u,              // pc9  s_cbranch_scc0 -> pc14
            0xBE800385u,              // pc10 s_mov_b32 s0, 5
            0xBF820002u,              // pc11 s_branch -> pc14
            0xBE800387u,              // pc12 s_mov_b32 s0, 7
            0xBF82FFFAu,              // pc13 s_branch -> pc8   (back-edge)
            0x7E0202F2u, 0x7E040280u, 0x7E0602F2u,
            0xF800180Fu, 0x03020100u, 0xBF810000u,
        };
        const std::vector<uint32_t> decoy =
            compile_fixture(decoy_sdst_cmp_ps, std::size(decoy_sdst_cmp_ps));
        CHECK(!decoy.empty(), "the decoy-destination variant recompiles");
        if (!decoy.empty()) {
            CHECK(prosper::test::uses_dispatcher(decoy),
                  "CONTROL: the decoy variant lowers through the CFG dispatcher too");
            // The two scan results are the discriminator for this arm. The restored program (asserted
            // TRUE by the control above) and this one differ only by the inserted decoy, so a FALSE
            // here is the scan changing its mind -- not a different program shape.
            CHECK(!fragment_vcc_branch_is_wave_uniform_for_test(
                      decoy_sdst_cmp_ps, std::size(decoy_sdst_cmp_ps), 7),
                  "CONTROL: the STATIC scan refuses this program, where it accepted the same program "
                  "without the decoy -- so this arm varies the scan and nothing else");
            CHECK(count_opcode(decoy, kOpGroupNonUniformAny) >= 1,
                  "#3595: a decoy VOPC writing a non-VCC scalar destination blocks the escape, so the "
                  "vote is taken -- the scan fails closed when it cannot identify VCC's producer");
        }
    }

    EXPECT_EQ(fails, 0);
}
