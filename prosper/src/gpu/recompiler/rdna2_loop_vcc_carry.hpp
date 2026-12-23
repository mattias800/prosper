#pragma once

// INTERNAL recompiler companion: loop-carried VCC when a loop body recycles VCC as scalar scratch
// (#4508). Used by the divergent-loop emitter in rdna2_emit_cfg.cpp.
//
// A structured loop gives VCC a header phi whenever VCC holds a lane mask on entry, and the phi
// needs a Bool from the continue block. A body that writes vcc_lo/vcc_hi with scalar ops leaves
// none: `rs.vcc == 0` says the pair now holds scalar data, which lives in rs.sreg[106]/[107].
// Compilers do this constantly -- VCC is the nearest free scratch pair -- and the loop then
// recomputes its predicate at the header:
//
//     header: v_cmp_lt_i32 vcc, s30, v4      ; redefines the whole pair
//             s_cbranch_vccz exit
//     body:   s_lshl_b32 vcc_lo, s30, 2      ; scratch
//             s_and_b32  vcc_hi, s30, 3      ; scratch
//             ...
//             s_branch header
//
// Space Adventure Cobra's per-pixel light loop is exactly this (three fragment programs, pc
// 102..173). The mask the phi would carry round the back-edge is never observed, so any Bool is a
// correct phi input -- the same degradation the SCC phi beside it already takes. What makes that
// sound is a proof, not the shape: VCC must be dead at the header in EVERY domain, so that neither
// a mask consumer nor a scalar read of either half can see the placeholder or the first
// iteration's entry mask. `ScalarMergeProof::AnyRead` is that proof; `MaskDomainOnly` would also
// admit a scalar read at the header, whose value on the entry path is a mask this model cannot
// hand out as data.
//
// CONFIDENCE: HIGH for the back-edge (the placeholder is unobservable by the proof); HIGH for the
// exit state (it restores the emitter's own "a mask write clobbers the pair" rule, see finish_exit).
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <cstdint>
#include <vector>

namespace prosper::gpu {

struct LoopVccCarry {
    // Whether each VCC half was tracked as scalar data at the END OF THE CHECK BLOCK. The canonical
    // exit leaves through that block, so this is the state the merge has to reproduce.
    bool check_tracks_half[2] = {false, false};
    // The half's header phi is no number on some edge (structured/loop_vcc_numbers.hpp), so neither
    // is what the exit takes from it.
    bool mixed_half[2] = {false, false};
    // The back-edge was closed with a placeholder: the body left VCC as scalar data.
    bool placeholder_backedge = false;
    // A direct break also carries the body's VCC to the merge, and the pair was proven dead at the
    // loop exit, so the same placeholder is the break edge's merge input (#4848).
    bool placeholder_reaches_merge = false;

    explicit LoopVccCarry(const RegState& at_check_end)
        : check_tracks_half{at_check_end.sreg.contains(106), at_check_end.sreg.contains(107)} {}

    // The Bool that closes the VCC header phi when the body left no mask. 0 means the loop cannot
    // be emitted; the terminal reason is logged here so the caller's `return false` is not silent.
    //
    // `merge_reads_body_vcc`: a direct break reaches the merge from inside the body, where VCC is
    // scalar data. The merge then joins the check block's mask with data, which has no Bool. That
    // join is unobservable when VCC is dead at the loop exit in every domain -- every path from
    // `exit_pc` redefines both halves before any read -- and then the placeholder is as good an
    // input there as on the back-edge. House of the Dead 2's light loops are this shape: the body
    // ends in `s_buffer_load_dword vcc_lo, ...` scratch, interior EXECZ breaks leave for the exit,
    // and the exit's third instruction is a `v_cmp` into VCC (program 0x407da20100, header pc
    // 2691, exit pc 3367, redefinition pc 3370). The proof is the same AnyRead walk the header
    // uses, so a mask read (v_cndmask e32, vccz, a pair source) or a data read of either half
    // before the redefinition still refuses, and names the blocker.
    // CONFIDENCE: HIGH -- a value no path reads cannot change the program's result.
    uint32_t backedge_value(SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                            const DivLoop& loop) {
        const uint32_t header_pc = loop.header_pc, exit_pc = loop.exit_pc;
        const bool merge_reads_body_vcc = loop.direct_exec_breaks || loop.direct_wave_breaks;
        if (merge_reads_body_vcc) {
            for (int half : {106, 107}) {
                ScalarMergeBlocker blocker;
                if (sgpr_dead_at_merge(ins, exit_pc, half, ScalarMergeProof::AnyRead, &blocker))
                    continue;
                log_recompile_diagnostic(
                    b.diagnostic, "recompile-reject", "terminal",
                    "loop-carried VCC is scalar data at the back-edge and a "
                    "direct break reaches the merge (header pc=%u) where "
                    "s%d is live (exit pc=%u blocker pc=%d kind=%s)",
                    header_pc, half, exit_pc,
                    blocker.pc == UINT32_MAX ? -1 : static_cast<int>(blocker.pc), blocker.kind);
                return 0;
            }
        }
        for (int half : {106, 107}) {
            ScalarMergeBlocker blocker;
            if (sgpr_dead_at_merge(ins, header_pc, half, ScalarMergeProof::AnyRead, &blocker))
                continue;
            // The proof can also give up at an instruction it does not model, and then names no
            // blocker; "is read" would be a claim nobody checked.
            if (blocker.pc == UINT32_MAX)
                log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                         "loop-carried VCC is scalar data at the back-edge and "
                                         "s%d could not be proven dead at header pc=%u",
                                         half, header_pc);
            else
                log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                         "loop-carried VCC is scalar data at the back-edge and "
                                         "s%d is read from header pc=%u before it is redefined "
                                         "(blocker pc=%u kind=%s)",
                                         half, header_pc, blocker.pc, blocker.kind);
            return 0;
        }
        placeholder_backedge = true;
        placeholder_reaches_merge = merge_reads_body_vcc;
        return b.bfalse();
    }

    // The direct-break edge's VCC at the merge: the body's mask, or the placeholder when
    // backedge_value proved the pair dead at the exit. 0 when neither exists.
    uint32_t merge_body_value(SpirvCompute& b, uint32_t body_vcc) const {
        if (body_vcc) return body_vcc;
        return placeholder_reaches_merge ? b.bfalse() : 0u;
    }

    // VCC with no header phi (no mask was live on entry) is not loop-carried, so a mask the BODY
    // created is still in rs.vcc at the merge, and its id does not dominate the merge. Same rule as
    // the body-created saved masks the emitter drops there: the merge takes the check block's VCC,
    // which dominates it, and a direct-break edge carrying a different body mask leaves VCC
    // untracked, so a later read refuses instead of naming an id from inside the loop. House of the
    // Dead 2 (0x407da20100, loop pc 743) builds such a mask at pc 774-775 and the if after the loop
    // made a VCC phi on it: invalid SPIR-V once the program compiled (#4848). Both loop emitters.
    // `body_edge`: a direct break reaches the merge from the body end.
    template <class Phis>
    static void exit_without_phi(RegState& rs, const Phis& phis, uint32_t check_vcc,
                                 bool body_edge) {
        for (const auto& phi : phis)
            if (phi.dom == 3) return;
        rs.vcc = !body_edge || rs.vcc == check_vcc ? check_vcc : 0u;
    }

    // Publish the loop's VCC view separately from ordinary numeric register PHIs.
    bool merge_exit(SpirvCompute& b, RegState& rs, uint32_t vcc_chk, uint32_t body_vcc,
                    const DivLoop& L, uint32_t chk_end, uint32_t body_end) const {
        if (!vcc_chk && !body_vcc) {
            // Absence joins absence; the scalar halves have their own DATA PHIs.
            rs.vcc = 0;
            return true;
        }
        if (!merge_has_mask(b, vcc_chk, body_vcc, L.header_pc)) return false;
        const uint32_t chk_value = vcc_chk;
        const uint32_t body_value = merge_body_value(b, body_vcc);
        const uint32_t merged =
            (L.direct_exec_breaks || L.direct_wave_breaks) && chk_value != body_value
                ? b.emit_phi_2way(b.t_bool, chk_value, chk_end, body_value, body_end)
                : chk_value;
        rs.vcc = merged;
        return true;
    }

    // Whether the merge can name VCC. With a placeholder back-edge, a direct-break edge reaches
    // the merge only when backedge_value proved VCC dead at the exit; merge_body_value supplies
    // that edge's input. Logs the reason when it cannot.
    bool merge_has_mask(SpirvCompute& b, uint32_t check_vcc, uint32_t body_vcc,
                        uint32_t header_pc) const {
        if (check_vcc && (body_vcc || placeholder_backedge)) return true;
        log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                 "loop exit cannot name VCC: check-mask=%d body-mask=%d "
                                 "(header pc=%u)",
                                 check_vcc != 0, body_vcc != 0, header_pc);
        return false;
    }

    // The counted-loop emitter's VCC phi when its body leaves VCC as scalar data (#4680). The
    // emitter keeps its own, older phi: a lane-mask Bool, created whenever VCC holds a mask before
    // the loop. A body that rewrites vcc_lo/vcc_hi with scalar ops leaves no mask to close it with.
    // Kena: Bridge of Spirits' wave64 light-list loop is exactly this, and it goes further than the
    // divergent loop above: VCC_HI IS the induction variable, read by the header's own test.
    //
    //     s_mov_b32 vcc_hi, 2                ; before the loop: scalar data
    //     header: s_cmp_lt_i32 vcc_hi, s34   ; scalar read of the half
    //             s_cbranch_scc0 exit
    //     body:   s_ashr_i32 vcc_lo, vcc_hi, 31 ... s_buffer_load_dwordx4 s[16:19], s[12:15], vcc_lo
    //             s_add_u32 vcc_hi, vcc_hi, 2
    //             s_branch header
    //
    // A placeholder Bool is a correct back-edge input when no MASK read of VCC is reachable from
    // the header before the pair is redefined: then no later iteration observes the phi. The EXIT
    // is a separate obligation the proof alone does not meet: its walk stops at a compare in the
    // condition region, so it never sees the code after the loop. The emitter therefore hands the
    // merge the check block's VCC, never the header phi (rdna2_emit_cfg.cpp, step 6), and a
    // half the check block overwrote with a mask leaves the merge untracked (finish_exit below).
    // Without that, a post-loop v_cndmask read this placeholder (#4680 review). Scalar reads are a different domain. The scalar halves are
    // loop-carried by their own u32 phis (the body writes them, so `loop_written_regs` lists
    // them), and operand_bits serves a tracked half before it considers the mask. So a half may be
    // READ AS DATA from the header only if it already held tracked scalar data before the loop:
    // otherwise its phi would be seeded with an invented zero where hardware holds the entry
    // mask's dword. That is the AnyRead / MaskDomainOnly split the divergent loop's comment
    // explains, applied per half: a half untracked at the preheader needs AnyRead, a tracked one
    // needs only MaskDomainOnly.
    //
    // Returns the placeholder, or 0 after logging why the back-edge cannot be closed.
    // CONFIDENCE: MED -- inside the loop the placeholder is unobservable by the proof, and every
    // scalar value the loop reads comes from its own phi seeded with the half's tracked entry value;
    // at the exit it relies on the merge taking the check block's VCC, which the post-loop test arms
    // pin for top-tested and bottom-tested loops.
    static uint32_t counted_backedge_value(SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                                           uint32_t header_pc, const bool tracked_at_entry[2]) {
        for (int half : {106, 107}) {
            const ScalarMergeProof proof = tracked_at_entry[half - 106]
                                               ? ScalarMergeProof::MaskDomainOnly
                                               : ScalarMergeProof::AnyRead;
            ScalarMergeBlocker blocker;
            if (sgpr_dead_at_merge(ins, header_pc, half, proof, &blocker)) continue;
            log_recompile_diagnostic(
                b.diagnostic, "recompile-reject", "terminal",
                "counted-loop body leaves VCC as scalar data at the back-edge "
                "and s%d is %s from header pc=%u (blocker pc=%d kind=%s, "
                "tracked-at-entry=%d)",
                half, proof == ScalarMergeProof::AnyRead ? "read" : "mask-read", header_pc,
                blocker.pc == UINT32_MAX ? -1 : static_cast<int>(blocker.pc), blocker.kind,
                tracked_at_entry[half - 106] ? 1 : 0);
            return 0;
        }
        return b.bfalse();
    }

    // After the merge phis. A VCC half that the loop writes as scalar data is loop-carried, so the
    // merge just installed its HEADER phi -- the scratch the previous iteration left. On the
    // canonical exit that is stale wherever the check block overwrote the half with a mask: every
    // mask write erases the scalar value it clobbers (`mask_write_clobbers_pair`), and
    // operand_bits serves a tracked rs.sreg entry before it considers the mask. Left in place, a
    // later `s_mov_b32 s1, vcc_lo` reads last iteration's scratch where hardware reads the exit
    // mask's dword. Untracked, it takes the exact ballot or rejects loudly, exactly as it does
    // after a compare in straight-line code.
    //
    // This runs for every loop, not only the placeholder path (#4526). Whether the back-edge
    // carried a real mask, a placeholder, or no VCC phi at all (no mask live before the loop)
    // makes no difference to what the check block did to the half on the way out. A direct break
    // can reach the merge with the half still scalar; a value that is a mask on one edge and data
    // on the other has no scalar representation either, so it is dropped there too.
    void finish_exit(RegState& rs) const {
        for (int half : {106, 107}) {
            if (check_tracks_half[half - 106] && !mixed_half[half - 106]) continue;
            rs.sreg.erase(half);
            rs.sreg_srt.erase(half);
        }
    }
};

}   // namespace prosper::gpu
