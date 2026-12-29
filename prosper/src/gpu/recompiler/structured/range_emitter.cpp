// range_emitter.cpp -- branch-free guest instructions, lowered one after the other.
#include "gpu/recompiler/structured/range_emitter.hpp"
#include "gpu/recompiler/rdna2_proved_words.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_reject_words.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"
#include "gpu/recompiler/rdna2_unresolved_operand.hpp"
#include "gpu/recompiler/rdna2_vector_word_trace.hpp"

namespace prosper::gpu::structured {

void RangeEmitter::omit_promoted_scalar_phis(std::set<int>& writes) const {
    for (int base : promoted_fragment_masks) {
        writes.erase(base);
        writes.erase(base + 1);
    }
}

void RangeEmitter::forget_promoted_scalar_words() {
    for (int base : promoted_fragment_masks) {
        rs.sreg.erase(base);
        rs.sreg.erase(base + 1);
    }
}

void RangeEmitter::skip_branch(uint32_t pc) {
    if (idx < q.ins.size() && q.ins[idx].pc == pc) ++idx;
}

void RangeEmitter::skip_through_branch(uint32_t pc) {
    while (idx < q.ins.size() && q.ins[idx].pc < pc) ++idx;
    skip_branch(pc);
}

uint32_t RangeEmitter::vget(int reg) const {
    return vreg_seed(b, rs, reg);
}
uint32_t RangeEmitter::sget(int reg) const {
    return scalar_merge_seed(b, rs, reg);
}

bool RangeEmitter::promote_fragment_masks(const Rdna2Inst& in) {
    for (const auto& [base, seed_pc] : fragment_mask_seed_pc) {
        if (in.pc != seed_pc) continue;
        const auto low = rs.sreg.find(base), high = rs.sreg.find(base + 1);
        // The static definition proof and the actual lowering must both supply words.
        // Missing resource-backed loads must remain a visible refusal, never a zero seed.
        if (low == rs.sreg.end() || high == rs.sreg.end()) {
            log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                     "fragment-loop-mask missing scalar definition s%d pc=%u", base,
                                     in.pc);
            return false;
        }
        const uint32_t lane = b.subgroup_local_id();
        const uint32_t word =
            b.sel(b.ucmp(Op_UGreaterThanEqual, lane, b.uconst(32)), high->second, low->second);
        const uint32_t bit = b.ibin(Op_BitwiseAnd, lane, b.uconst(31));
        rs.sreg_bool[base] =
            b.ucmp(Op_INotEqual,
                   b.ibin(Op_BitwiseAnd, b.ibin(Op_ShiftRightLogical, word, bit), b.uconst(1)),
                   b.uconst(0));
        rs.sreg_bool_narrowed[base] = true;
        promoted_fragment_masks.insert(base);
    }
    return true;
}

bool RangeEmitter::store_ngg_trace(const Rdna2Inst& in, uint32_t entry_exec) {
    const auto value = rs.vreg.find(static_cast<int>(b.ngg_probe_trace_vgpr));
    if (value == rs.vreg.end()) {
        log_recompile_diagnostic(b.diagnostic, "ngg-trace-reject", "terminal",
                                 "pc=%u missing-vgpr=%u", in.pc, b.ngg_probe_trace_vgpr);
        return false;
    }
    b.store_output_word(value->second, kNggTraceProbeWords, kNggTraceValueWord, entry_exec);
    b.store_output_word(b.uconst(1), kNggTraceProbeWords, kNggTraceHitWord, entry_exec);
    b.ngg_probe_trace_seen = true;
    return true;
}

void RangeEmitter::report_unlowered(const Rdna2Inst& in, bool handled) const {
    // Reports the instruction that fails recompilation: the first unsupported op or unresolved
    // resource that makes a shader return empty. NOT gated on PROSPER_DBG: that gate suppressed
    // the RECORDING as well as the printing, and the recording is what the unconditional skip
    // line reads. This site fires once per failing compile, so the
    // formatting cost it now always pays is one string per rejected shader.
    // `mode` separates the two rejections that used to print identically and want
    // OPPOSITE work (#2412). `unknown-encoding` (handled=false) means no lowering
    // exists — write the emitter. `unresolved-operand` (handled=true, ok=false)
    // means the lowering exists and could not resolve an operand or a V#/T#/S#
    // through the resource table — the emitter is fine and the descriptor is the
    // defect. GTA V's black 3D world is the worked example: its top three rejected
    // instructions are buffer_store_dword / buffer_load_dwordx2 / buffer_load_dword,
    // all lowered already, so a census without this field reads as "implement
    // MUBUF" when nothing about MUBUF is missing.
    // Shader identity (#2412): the reject lines carry a program-local pc and nothing
    // else, so a census cannot group them by SHADER -- which is the unit that matters,
    // since 24,485 skipped GTA V draws turned out to be 43 distinct shaders. The first
    // code dword plus the span identifies one cheaply and stably.
    // A third `mode`. The emitter sets `stage_reject_*` when it DECODED the
    // instruction, resolved every operand, and still cannot lower it in THIS stage
    // -- a cross-lane operation in a shell with no guest wave. Neither existing
    // value describes that: `unknown-encoding` sends the reader to write an
    // emitter that already exists, and `unresolved-operand` sends them to the
    // resource table, which is not involved. The reason itself is appended so the
    // ONE terminal line records the cause; a second line would be recorded after
    // this one and overwrite it (#3135). `words` has every dword, NSA addresses too.
    const bool stage_unsupported = b.stage_reject_pc == in.pc && !b.stage_reject_reason.empty();
    log_recompile_diagnostic(
        b.diagnostic, "recompile-reject", "terminal",
        "sh=%08x/%zu mode=%s%s%s pc=%u words=%s fmt=%d op=0x%x "
        "dst=%d(kind%d) src=%d(k%d),%d(k%d),%d(k%d) dmask=0x%x "
        "dim=%u glc=%d len=%u modifier=%d dpp=%d sdwa=%u/%u/%u/%u "
        "sext=%d/%d%s",
        q.dwords ? q.code[0] : 0u, q.dwords,
        stage_unsupported ? "unsupported-in-stage"
                          : (handled ? "unresolved-operand" : "unknown-encoding"),
        stage_unsupported ? " reason=" : "", stage_unsupported ? b.stage_reject_reason.c_str() : "",
        in.pc, reject_words_text(in).c_str(), (int)in.fmt, in.opcode, in.dst.value,
        (int)in.dst.kind, in.src[0].value, (int)in.src[0].kind, in.src[1].value,
        (int)in.src[1].kind, in.src[2].value, (int)in.src[2].kind, in.mimg_dmask, in.mimg_dim,
        (int)in.mimg_glc, in.len_dwords, (int)in.has_modifier, (int)in.has_dpp, in.sdwa_dst_sel,
        in.sdwa_dst_unused, in.sdwa_src0_sel, in.sdwa_src1_sel,
        // The four selects alone cannot distinguish the zero- from the sign-extending
        // form of one encoding, and they are different operations (#2013).
        (int)in.sdwa_src0_sext, (int)in.sdwa_src1_sext,
        stage_unsupported || !handled ? "" : unresolved_operand_text(b, rs, in).c_str());
}

bool RangeEmitter::emit_instruction(const Rdna2Inst& in) {
    const LoopRootTrace root_trace(b.loop_blanket_roots_read, in);
    bool ok = true;
    const uint32_t trace_entry_exec = rs.exec_narrowed ? rs.exec : 0;
    refresh_proved_words(b, rs, in);
    prepare_saved_mask_word_write(b, rs, in);
    const SavedB64MaskSnapshot saved_masks = snapshot_saved_b64_masks(b, rs, in);
    const bool handled =
        emit_alu(b, rs, in, ok, q.allow_exec_update, &safe, q.allow_smem, q.rt, wave_ok);
    if (handled && ok)
        record_scalar_write(rs, in, allows_compute_scalar_vcc_bridge(b), saved_masks);
    publish_parked_reload(b, rs, in);
    if (handled && ok) retain_saved_mask_words(b, rs, in);
    if (!handled || !ok) {
        report_unlowered(in, handled);
        return false;
    }
    if (!promote_fragment_masks(in)) return false;
    // Shader I/O tap: snapshot this instruction's destination VGPR (+3) if it is the tapped PC.
    if (in.pc == b.tap_pc && in.dst.kind == OperandKind::VGPR) {
        auto tv = [&](int r) {
            auto it = rs.vreg.find(r);
            return it == rs.vreg.end() ? b.uconst(0) : it->second;
        };
        b.set_tap(tv(in.dst.value), tv(in.dst.value + 1), tv(in.dst.value + 2),
                  b.is_fragment ? b.uconst(0x3f800000u) : tv(in.dst.value + 3));   // see README
    }
    return in.pc != b.ngg_probe_trace_pc || store_ngg_trace(in, trace_entry_exec);
}

bool RangeEmitter::emit(uint32_t pc_lo, uint32_t pc_hi) {
    for (; idx < q.ins.size(); ++idx) {
        const Rdna2Inst& in = q.ins[idx];
        if (in.is_end || in.pc >= pc_hi) break;
        if (in.pc < pc_lo) continue;
        if (q.dead_masks.count(in.pc)) continue;
        if (in.fmt == Rdna2Format::EXP) {
            if (!q.exp_fn(rs, in)) return false;
            continue;
        }
        if (!emit_instruction(in)) return false;
    }
    return true;
}

}   // namespace prosper::gpu::structured
