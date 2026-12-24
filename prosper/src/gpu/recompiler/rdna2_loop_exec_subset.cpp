// EXEC subset facts that survive a structured loop header (#5039).
//
// A word defined before a loop under EXEC E and accumulated inside it under a narrower EXEC stays
// defined in every lane the loop reads it from, but only if the walk can prove that the loop's EXEC
// is still within E. Two facts carry that proof across the header:
//   - a VOPC mask is EXEC & comparison, so it is a subset of the EXEC it was computed under, and
//     `s_mov_b64 exec, sX` / `s_andn2_b64 exec, sX, ...` keep EXEC inside it;
//   - the header EXEC phi is a subset of the preheader EXEC when every back edge carries a subset
//     of it. That is an induction over iterations: the walk assumes it at the header, and the back
//     edge checks it from the facts the body recorded, using the assumption for the iteration that
//     entered the body, as the induction step allows. A loop whose check fails is refused.
//   - a saved mask's header phi is a subset of its preheader value when the loop only clears lanes of
//     it (loop_only_clears_mask). A switch inside a loop is compiled to that: one pair holds the lanes
//     still looping, each case reloads EXEC from it, and leaving clears bits. Its joins keep the
//     fact (join_structured_saved_masks).
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_loop_exec_data.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace prosper::gpu {
namespace {

bool writes_exec(const Rdna2Inst& in) {
    bool exec = false;
    for_each_scalar_write(in, [&](int base, uint32_t width) {
        exec |= base <= 127 && base + static_cast<int>(width) > 126;
    });
    return exec || rdna2_instruction_may_change_exec(in);
}

bool sgpr_pair(const Operand& operand) {
    return operand.kind == OperandKind::SGPR ||
           (operand.kind == OperandKind::Special && (operand.value == 106 || operand.value == 126));
}

// The EXEC writers whose new value can be a subset of the EXEC they replace: a CMPX; an S_MOV_B64
// from a register pair; an S_AND_B64 / S_ANDN2_B64 into EXEC; an AND-family SAVEEXEC. Whether the
// written value really is a subset is not decided here: the back edge checks the recorded facts.
// Any other EXEC writer (an OR, a NOT, a literal, a relative move) makes the loop no candidate.
bool narrowing_exec_form(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::VOPC) return vopc_is_cmpx(in.opcode);
    if (in.has_literal) return false;
    if (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeAndSaveexecB64) return true;
    if (in.dst.value != 126) return false;
    if (in.fmt == Rdna2Format::SOP1) return in.opcode == kSop1OpcodeMovB64 && sgpr_pair(in.src[0]);
    if (in.fmt == Rdna2Format::SOP2) return in.opcode == 0x0fu || in.opcode == 0x15u;
    return false;
}

// S_ORN2_SAVEEXEC_B64 sX, EXEC turns every lane on for a wave operation, and S_MOV_B64 EXEC, sX ends
// that. True when the pair stands in one stretch without a branch or another write of EXEC or sX, so
// the loop's EXEC is the same after it.
bool restored_whole_wave(const std::vector<Rdna2Inst>& ins, size_t at) {
    const Rdna2Inst& save = ins[at];
    if (save.fmt != Rdna2Format::SOP1 || save.opcode != kSop1OpcodeOrn2SaveexecB64 ||
        save.src[0].value != 126 || !sgpr_pair(save.src[0]) || !sgpr_pair(save.dst))
        return false;
    const int saved = save.dst.value;
    for (size_t i = at + 1; i < ins.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        if (writes_exec(in))
            return in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64 &&
                   in.dst.value == 126 && sgpr_pair(in.src[0]) && in.src[0].value == saved &&
                   std::ranges::none_of(ins, [&](const Rdna2Inst& jump) {
                       return jump.fmt == Rdna2Format::SOPP &&
                              sopp_opcode_is_direct_branch(jump.opcode) &&
                              branch_target(jump) > save.pc && branch_target(jump) <= in.pc;
                   });
        bool ends = in.is_end || rdna2_may_write_unnamed_register_or_leave_cfg(in) ||
                    (in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode)) ||
                    (saved == 106 && writes_vcc_as_mask(in));
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            ends |= base <= saved + 1 && base + static_cast<int>(width) > saved;
        });
        if (ends) return false;
    }
    return false;
}

}   // namespace

bool loop_only_clears_mask(const std::vector<Rdna2Inst>& ins, const DivLoop& loop, int reg) {
    const auto is_pair = [&](const Operand& operand) {
        return operand.kind == OperandKind::SGPR && operand.value == reg;
    };
    return std::ranges::all_of(ins, [&](const Rdna2Inst& in) {
        if (in.pc < loop.header_pc || in.pc > loop.backedge_pc) return true;
        bool writes = rdna2_may_write_unnamed_register_or_leave_cfg(in);
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            writes |= base <= reg + 1 && base + static_cast<int>(width) > reg;
        });
        if (!writes) return true;
        if (in.fmt != Rdna2Format::SOP2 || !is_pair(in.dst)) return false;
        // CONFIDENCE: HIGH -- RDNA2 ISA 70648 section 12.1: D = S0 & S1, D = S0 & ~S1.
        if (in.opcode == 0x15u) return is_pair(in.src[0]);
        return in.opcode == 0x0fu && (is_pair(in.src[0]) || is_pair(in.src[1]));
    });
}

uint32_t exec_masked_predicate(SpirvCompute& b, RegState& rs, uint32_t cmp) {
    if (!rs.exec_narrowed) return cmp;
    const uint32_t masked = b.bsel(rs.exec, cmp, b.bfalse());
    // CONFIDENCE: HIGH -- ISA 70648 3.9: VCC[n] = EXEC[n] & (test passed for thread n). The
    // selected value is false wherever EXEC is, so it names a subset of this EXEC value.
    if (masked && masked != rs.exec && !rs.exec_subset_of.contains(masked))
        rs.exec_subset_of[masked] = rs.exec;
    return masked;
}

uint32_t merge_exec_arm(SpirvCompute& b, RegState& rs, uint32_t skipped_exec,
                        uint32_t skipped_block, uint32_t taken_exec, uint32_t taken_block) {
    const uint32_t merged =
        b.emit_phi_2way(b.t_bool, skipped_exec, skipped_block, taken_exec, taken_block);
    record_exec_join(rs, merged, skipped_exec, taken_exec);
    return merged;
}

LoopExecSubset::LoopExecSubset(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                               const DivLoop& loop, const RegState& entry)
    : header_pc_(loop.header_pc), backedge_pc_(loop.backedge_pc) {
    exec_written_ = std::ranges::any_of(ins, [&](const Rdna2Inst& in) {
        return in.pc >= loop.header_pc && in.pc <= loop.backedge_pc && writes_exec(in);
    });
    certified_ = b.is_compute && narrowing_loop_exec_admission(ins, loop, entry);
    // An independent EXEC bound supplies DATA ancestry without adding route permission.
    data_certified_ = !certified_ && native_loop_data_exec_bound(b, ins, loop, entry);
    // Fragment loops only. A fragment invocation stays in a structured loop until the complete
    // guest wave leaves it, so the header EXEC is a wave fact. A compute loop leaves per invocation,
    // and its certificate also requires a lane-local body (narrowing_loop_exec_admission), which
    // this checked proof does not establish.
    if (certified_ || !b.is_fragment) return;
    bool narrows = false;
    for (size_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        if (in.pc < loop.header_pc || in.pc >= loop.backedge_pc || !writes_exec(in)) continue;
        if (restored_whole_wave(ins, i)) continue;
        if (!narrowing_exec_form(in)) return;
        narrows = true;
    }
    checked_ = narrows;
}

bool LoopExecSubset::holds(SpirvCompute& b, const RegState& rs) const {
    // Without a phi the value has to be the preheader's: joins keep an EXEC neither side changed.
    if (!exec_written_ && rs.exec != preheader_exec_) {
        log_recompile_diagnostic(b.diagnostic, "loop-exec-write-unlisted", "terminal",
                                 "a loop without a listed EXEC write changed EXEC");
        return false;
    }
    if (certified_ || !checked_) return true;
    // CONFIDENCE: HIGH -- the induction step: the body entered with header EXEC H, H within the
    // preheader EXEC P by the hypothesis, and computed its final EXEC from H. If that value is
    // within P (directly or through H), every header value is within P.
    // An un-narrowed preheader EXEC is the whole wave, which contains every EXEC value.
    if (rs.exec && (preheader_full_ || exec_within(rs, rs.exec, preheader_exec_))) return true;
    log_recompile_diagnostic(
        b.diagnostic, "loop-exec-subset-unproved", "terminal",
        "a loop's back-edge EXEC is not a proved subset of its preheader EXEC");
    log_recompile_diagnostic(b.diagnostic, "loop-exec-subset-gap", "consequent",
                             "header=%u backedge=%u preheader EXEC%s, back edge EXEC%s", header_pc_,
                             backedge_pc_, describe_exec_chain(rs, preheader_exec_).c_str(),
                             describe_exec_chain(rs, rs.exec).c_str());
    return false;
}

}   // namespace prosper::gpu
