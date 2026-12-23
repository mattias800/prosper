// barrier_phases.cpp -- a compute program emitted as barrier-free phases with the guest barriers
// between them.
#include "gpu/recompiler/diagnostics_enabled.hpp"
#include "gpu/recompiler/dispatcher/region_entry.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_readfirstlane.hpp"
#include "gpu/recompiler/rdna2_dpp_row_ror8.hpp"
#include "gpu/recompiler/rdna2_dpp_row_shr.hpp"
#include "gpu/recompiler/rdna2_portable_mask_dispatch.hpp"
#include "gpu/recompiler/rdna2_readlane_route.hpp"
#include "gpu/recompiler/structured/body_request.hpp"

#include <algorithm>
#include <cstdio>

namespace prosper::gpu::structured {
namespace {

// Marks where a phase or a guard prefix ends, so the dispatcher has an end block.
void append_emitter_only_end(std::vector<Rdna2Inst>& region, uint32_t pc) {
    Rdna2Inst end;
    end.pc = pc;
    end.fmt = Rdna2Format::SOPP;
    end.opcode = 0x01u;
    end.len_dwords = 1;
    end.is_end = true;
    end.synthetic_terminator = true;
    region.push_back(end);
}

bool declare_phase_scratch(SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                           const BarrierPhasedCompute& phased, const DispatcherServices& services) {
    // Every phase shares one immutable Workgroup OpTypeArray. Size it from the complete
    // phased stream before the first dispatcher: a later portable DPP operation needs a
    // second per-lane plane even when the earlier phase needed only votes/liveness.
    if (!b.native_subgroup_size) {
        const uint32_t wave_count = (b.local_count + b.wave_size - 1) / b.wave_size;
        const uint32_t padded_lanes = wave_count * b.wave_size;
        const bool has_portable_dpp =
            std::any_of(ins.begin(), ins.begin() + phased.end_index, [&b](const Rdna2Inst& in) {
                return is_inplace_vadd_nc_u32_dpp_row_shr(in) ||
                       is_inplace_vmax_u32_dpp_row_shr(in) || is_inplace_vor_b32_dpp_row_shr(in) ||
                       (b.ngg_workgroup_shell && is_dpp_row_shr_bounded(in)) ||
                       dpp_row_ror8_op(in) != DppRowRor8Op::None;
            });
        const uint32_t scratch_dwords =
            padded_lanes +
            ((has_portable_dpp || services.readfirstlane || services.bpermute) ? padded_lanes
                                                                               : 0u) +
            wave_count + 1;
        if (!b.declare_cfg_scratch(scratch_dwords)) return false;
    }
    return true;
}

// Emits the prefix and enters the guarded selection. `merge_label` closes it.
bool open_guard(SpirvCompute& b, RegState& rs, const BodyRequest& q,
                const BarrierPhasedCompute& phased, const DispatcherServices& services,
                uint32_t& merge_label) {
    // Padded invocations cannot follow a divergent extent guard around this selection.
    // Keep that uncommon combination on the existing fail-closed path; the unguarded
    // phase form below is the one proved safe for partial workgroups.
    if (q.initial_dispatch_active) return false;
    std::vector<Rdna2Inst> prefix(q.ins.begin(), q.ins.begin() + phased.guard_index);
    const bool portable_service_prefix =
        !b.native_subgroup_size &&
        (services.mask_reduction || services.readfirstlane || services.bpermute);
    if (!prefix.empty() && portable_service_prefix) {
        // The uniform guard prefix is a complete region too. A common wave service
        // needs a dispatcher end block even though the real END follows the body.
        // No guest edge crosses this proven split; preserve SCC for the guard.
        append_emitter_only_end(prefix, q.ins[phased.guard_index].pc);
    }
    if (!prefix.empty() &&
        !emit_body(b, rs, prefix, q.safe, q.rt, q.allow_exec_update, q.allow_smem, q.exp_fn, q.code,
                   q.dwords, &q.dead_masks, portable_service_prefix))
        return false;
    if (!scalar_condition_defined(b, rs, q.ins[phased.guard_index].pc)) return false;
    const uint32_t execute_body =
        q.ins[phased.guard_index].opcode == 0x04 ? rs.scc : b.logical_not(rs.scc);
    const uint32_t body_label = b.id();
    merge_label = b.id();
    b.emit_selmerge(merge_label);
    b.emit_condbranch(execute_body, body_label, merge_label);
    b.emit_label(body_label);
    return true;
}

}   // namespace

DispatcherServices find_dispatcher_services(const SpirvCompute& b,
                                            const std::vector<Rdna2Inst>& ins) {
    DispatcherServices found;
    found.mask_reduction =
        b.is_compute && b.wave_size == 64 && !b.native_subgroup_size && b.local_count >= 64 &&
        b.local_count % 64 == 0 && std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
            if (in.fmt != Rdna2Format::SOP1 || !sop1_opcode_reduces_b64(in.opcode)) return false;
            // S_FLBIT of an SGPR pair is usually scalar data, which needs no phase.
            return (in.src[0].kind == OperandKind::SGPR && in.opcode != kSop1OpcodeFlbitI32B64) ||
                   (in.src[0].kind == OperandKind::Special &&
                    (in.src[0].value == 106 || in.src[0].value == 126));
        });
    found.readfirstlane = owned_or_portable_readfirstlane_enabled(b) &&
                          std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
                              return in.fmt == Rdna2Format::VOP1 && in.opcode == 0x02;
                          });
    found.bpermute = b.is_compute && !b.native_subgroup_size &&
                     std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
                         return in.fmt == Rdna2Format::DS && in.opcode == kDsOpcodeBpermuteB32;
                     });
    found.row_fadd =
        b.is_compute && needs_compute_dpp_row_fadd_dispatcher(ins, b.native_subgroup_size);
    found.row_integer = b.is_compute && needs_compute_dpp_row_shr_dispatcher(
                                            ins, b.ngg_workgroup_shell, b.native_subgroup_size);
    return found;
}

// A large generated compute kernel may put a workgroup-uniform scalar early-out around several
// barrier-separated phases, then use arbitrary (but barrier-free) control flow in its final
// phase. The whole-stream CFG dispatcher cannot legally place an OpControlBarrier in one switch
// case, while the narrow structurizer rejects the final phase's branch graph. Peel the terminal
// scalar guard and compile each barrier-free phase independently. Every invocation in one
// workgroup takes the guard together, and no guest edge may cross a split, so each explicit
// barrier remains uniform while the final phase can use the ordinary CFG dispatcher.
bool emit_barrier_phases(SpirvCompute& b, RegState& rs, const BodyRequest& q,
                         const BarrierPhasedCompute& phased, const DispatcherServices& services,
                         const EmitPhase& emit_unguarded_phase) {
    if (!declare_phase_scratch(b, q.ins, phased, services)) return false;
    uint32_t merge_label = 0;
    if (phased.guarded && !open_guard(b, rs, q, phased, services, merge_label)) return false;

    auto emit_phase = [&](std::vector<Rdna2Inst>& phase, size_t begin, size_t end) {
        if (!phase.empty()) dispatcher::seed_word_census(rs, b.wave_size, phase.front().pc, false);
        // Unguarded phases are admitted specifically because the whole-stream exact-wave
        // dispatcher was blocked by a guest barrier. Use that dispatcher directly for each
        // now barrier-free region; re-entering the narrow structurizer could reject the same
        // backward-else/complex shape before it ever reaches the fallback.
        if (!phased.guarded || q.initial_dispatch_active) return emit_unguarded_phase(begin, end);
        return emit_body(b, rs, phase, q.safe, q.rt, q.allow_exec_update, q.allow_smem, q.exp_fn,
                         q.code, q.dwords, &q.dead_masks, true, 0, false,
                         q.force_lds_fminmax_dispatcher);
    };

    size_t phase_begin = phased.guarded ? phased.guard_index + 1 : 0;
    for (size_t barrier_index : phased.barriers) {
        std::vector<Rdna2Inst> phase(q.ins.begin() + phase_begin, q.ins.begin() + barrier_index);
        if (!phase.empty()) {
            // A phase is a complete control-flow region even though the guest's real
            // S_ENDPGM follows the final phase. The arbitrary-CFG fallback requires an end
            // block so its persistent dispatcher can become inactive and rejoin this outer
            // barrier sequence. Give each proven split a synthetic, emitter-only terminator
            // at the boundary; no branch crosses the boundary (proved above), and the raw
            // barrier remains emitted exactly once by this outer shell.
            append_emitter_only_end(phase, q.ins[barrier_index].pc);
            if (diagnostics_enabled())
                std::fprintf(stderr, "[compute-phase] begin=%u end=%u barrier=%u\n",
                             phase.front().pc, phase[phase.size() - 2].pc, q.ins[barrier_index].pc);
            if (!emit_phase(phase, phase_begin, barrier_index)) {
                log_recompile_diagnostic(b.diagnostic, "compute-phase-reject", "consequent",
                                         "begin=%u end=%u", phase.front().pc,
                                         phase[phase.size() - 2].pc);
                return false;
            }
        }
        b.barrier();
        phase_begin = barrier_index + 1;
    }
    std::vector<Rdna2Inst> tail(q.ins.begin() + phase_begin, q.ins.end());
    if (!tail.empty()) {
        if (diagnostics_enabled())
            std::fprintf(stderr, "[compute-phase] begin=%u end=%u tail=1\n", tail.front().pc,
                         tail.back().pc);
        if (!emit_phase(tail, phase_begin, q.ins.size())) {
            log_recompile_diagnostic(b.diagnostic, "compute-phase-reject", "consequent",
                                     "begin=%u end=%u tail=1", tail.front().pc, tail.back().pc);
            return false;
        }
    }
    if (phased.guarded) {
        b.emit_branch(merge_label);
        b.emit_label(merge_label);
        // This join deliberately merges NOTHING -- no phis, and no meet for sreg_srt,
        // sreg_bool, sreg_written or sreg_ud_alias. That is safe only because the peeled
        // guard is TERMINAL: `tail` runs to ins.end(), so no guest instruction follows this
        // label and nothing can consume a per-path fact that escaped it. If
        // analyze_barrier_phased_compute is ever relaxed to peel a NON-terminal guard, every
        // one of those domains becomes a silent hole here at once, and each needs the
        // treatment the ordinary if-only region gets (#1773 added merge_ud_alias there).
    }
    if (q.initial_dispatch_active) b.partial_barrier_phases_emitted = true;
    return true;
}

}   // namespace prosper::gpu::structured
