#include "gpu/recompiler/rdna2_cfg_descriptor_sregs.hpp"
#include "gpu/recompiler/rdna2_relative_vgpr_source.hpp"
#include "gpu/recompiler/ir/cfg/exec_relation_consumer.hpp"
#include "gpu/recompiler/ir/cfg/structured_if_cursor.hpp"
// rdna2_emit_cfg.cpp — emit_body: chooses how a program's control flow is emitted, and holds the
// structured emitters. The CFG dispatcher lives in dispatcher/.
#include <atomic>
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include "gpu/recompiler/ir/cfg/structured_loop_cursor.hpp"
#include "gpu/recompiler/smem_x16_descriptor_proof.hpp"
#include "gpu/recompiler/fragment_packet_definedness.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"
#include "gpu/recompiler/ir/ops/vector_carry.hpp"
#include "gpu/diagnostics/diagnostic_selectors.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_trip_bound.hpp"
#include "gpu/recompiler/rdna2_reject_words.hpp"
#include "gpu/recompiler/rdna2_portable_mask_dispatch.hpp"
#include "gpu/recompiler/rdna2_counted_loop_guard.hpp"
#include "gpu/recompiler/rdna2_dead_wave_masks.hpp"
#include "gpu/recompiler/rdna2_exec_skip_region.hpp"
#include "gpu/recompiler/rdna2_lane_slot_carry.hpp"
#include "gpu/recompiler/rdna2_loop_vcc_carry.hpp"
#include "gpu/recompiler/rdna2_loop_exec_widening.hpp"
#include "gpu/recompiler/rdna2_loop_wave_scalar_route.hpp"
#include "gpu/recompiler/rdna2_mask_half_alias.hpp"
#include "gpu/recompiler/rdna2_barrier_mask_halves.hpp"
#include "gpu/recompiler/rdna2_spill_slot_domain.hpp"
#include "gpu/recompiler/rdna2_unresolved_operand.hpp"
#include "gpu/recompiler/rdna2_spilled_mask_halves.hpp"
#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_native_parameter_base.hpp"
#include "gpu/recompiler/rdna2_wave32_dispatch_words.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"
#include "gpu/recompiler/rdna2_copy_continuation.hpp"
#include "gpu/recompiler/rdna2_local_vcc_data.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_cf9200_contract.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_compute_contracts.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_packed_pointer.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_buffer_shadow.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_pointer_analysis.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <algorithm>
#include <bit>
#include <cstdarg>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_dpp_row_shr.hpp"
#include "gpu/recompiler/rdna2_dpp_row_ror8.hpp"
#include "gpu/recompiler/rdna2_compute_quad_init.hpp"
#include "gpu/recompiler/rdna2_dpp_quad_or.hpp"
#include "gpu/recompiler/fragment_loop_mask.hpp"
#include "gpu/recompiler/rdna2_entry_vcc.hpp"
#include "gpu/recompiler/rdna2_readlane_route.hpp"
#include "gpu/recompiler/rdna2_cfg_readfirstlane.hpp"
#include "gpu/recompiler/fragment_packet_mask_requirements.hpp"
#include "gpu/recompiler/rdna2_structured_mask_reductions.hpp"
#include "gpu/recompiler/rdna2_structured_saved_masks.hpp"
#include "gpu/recompiler/ir/cfg/dispatch_blocks.hpp"
#include "gpu/recompiler/ir/cfg/service_census.hpp"
#include "gpu/recompiler/diagnostics_enabled.hpp"
#include "gpu/recompiler/structured/routes.hpp"

namespace prosper::gpu {

// Emit the instruction body (shared by every stage). Handles a single recognized COUNTED loop as a real
// structured SPIR-V loop (OpLoopMerge + OpPhi for loop-carried registers); loop-FREE streams walk straight
// through, byte-identical to the pre-loop-feature behavior. `exp_fn` handles an EXP instruction per stage
// (compute: reject; fragment: MRT color; vertex: POS/PARAM). Returns false if any instruction is
// unsupported. allow_exec_update / allow_smem match the stage's emit_alu flags.
bool emit_body(SpirvCompute& b, RegState& rs, const std::vector<Rdna2Inst>& ins,
               const std::unordered_set<uint32_t>& safe, const ShaderResourceTable* rt,
               bool allow_exec_update, bool allow_smem,
               const std::function<bool(RegState&, const Rdna2Inst&)>& exp_fn,
               const uint32_t* code, size_t dwords,
               const std::unordered_set<uint32_t>* inherited_dead_masks,
               bool allow_cfg_dispatcher,
               uint32_t initial_dispatch_active,
               bool force_barrier_phases,
               bool force_lds_fminmax_dispatcher) {
    if (!native_parameter_base_region(b, ins)) return false;
    // code/dwords: raw stream for forward-if target checks; inherited_dead_masks keeps
    // whole-shader liveness valid when a barrier-separated body is compiled in phases.
    ir::cfg::ExecRelationScope exec_relations(b);
    prepare_ngg_row_source_proof(b, rs, ins);
    SavedMaskCopyBodyScope copy_scope(b, rs, ins, code, dwords, initial_dispatch_active);
    PortableMaskHalfBodyScope half_scope(b, rs, ins);
    rs.max_vgpr = std::max(rs.max_vgpr, allocated_vgpr_max(ins, b.compute_allocated_vgprs));
    if (!b.cselect_b64_low_only_analysis_done) {
        b.cselect_b64_low_only_pcs = proven_cselect_b64_low_only_pcs(ins);
        b.cselect_b64_low_only_analysis_done = true;
    }
    if (!b.vcc_b32_low_only_analysis_done) {
        b.vcc_b32_low_only_pcs = proven_wave64_vcc_b32_low_only_pcs(ins);
        b.vcc_b32_low_only_analysis_done = true;
    }
    b.vcc_local_scalar_write_pcs = proven_local_vcc_scalar_write_pcs(ins);
    if (!b.structured_wave64_mask_reduction_analysis_done) {
        b.structured_wave64_mask_reduction_pcs =
            proven_structured_wave64_mask_reduction_pcs(ins);
        b.structured_wave64_mask_reduction_analysis_done = true;
    }
    if (!rs.smem_x16_descriptor_analysis_done) {
        rs.smem_x16_descriptor_loads = proven_smem_x16_descriptor_loads(ins, rt, b.wave_size);
        rs.smem_x16_descriptor_analysis_done = true;
    }
    seed_smem_pointer_provenance(rs, ins);
    if (!rs.smem_x2_descriptor_fragment_analysis_done) {
        rs.smem_x2_descriptor_fragment_loads =
            proven_smem_x2_descriptor_fragment_loads(ins, rt, b.wave_size);
        rs.smem_x2_descriptor_fragment_analysis_done = true;
    }
    // Fold PC-relative embedded-table loads (s_getpc_b64-built V#s) before the walk — emit_alu's
    // SMEM/MUBUF/SOP1 handlers consult the proven table maps (#273/#1054).
    if (code) {
        PcrelTables tables = detect_pcrel_tables(ins, code, dwords);
        rs.mubuf_pcrel_tables = std::move(tables.mubuf);
        rs.smem_pcrel_tables = std::move(tables.smem);
        rs.mtbuf_pcrel_tables = std::move(tables.mtbuf);
    }
    if (b.is_compute && b.compute_allocated_vgprs &&
        allocated_relative_write_needs_dispatcher(ins)) {
        // Relative reads observe padding words outside the static structured-join inventory.
        // Retain normal body proofs above; the dispatcher carries the full declared bank.
        if (!allow_cfg_dispatcher) return false;
        return emit_cfg_state_machine(b, rs, ins, safe, rt, allow_exec_update, allow_smem, exp_fn,
                                      code, dwords, initial_dispatch_active,
                                      force_lds_fminmax_dispatcher);
    }
    if (b.is_compute && std::any_of(ins.begin(), ins.end(), compute_dpp_quad_or)) {
        if (!allow_cfg_dispatcher || std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
                return in.fmt == Rdna2Format::SOPP && in.opcode == 0x0au;
            }))
            return false;
        return emit_cfg_state_machine(b, rs, ins, safe, rt, allow_exec_update, allow_smem, exp_fn,
                                      code, dwords, initial_dispatch_active);
    }
    std::unordered_set<uint32_t> local_dead_masks;
    if (!inherited_dead_masks) local_dead_masks = dead_wave_mask_writes(ins);
    const std::unordered_set<uint32_t>& dead_masks = inherited_dead_masks
        ? *inherited_dead_masks : local_dead_masks;
    const structured::BodyRequest request{ins,
                                          safe,
                                          rt,
                                          allow_exec_update,
                                          allow_smem,
                                          exp_fn,
                                          code,
                                          dwords,
                                          dead_masks,
                                          allow_cfg_dispatcher,
                                          initial_dispatch_active,
                                          force_barrier_phases,
                                          force_lds_fminmax_dispatcher};
    const auto services = structured::find_dispatcher_services(b, ins);
    if (b.is_compute) {
        const BarrierPhasedCompute phased = analyze_barrier_phased_compute(ins);
        if (phased.found &&
            (phased.guarded || initial_dispatch_active || force_barrier_phases || services.any())) {
            NativeBarrierHalfProof barrier_halves(b, ins, code, dwords, phased.guarded,
                                                  initial_dispatch_active);
            return structured::emit_barrier_phases(
                b, rs, request, phased, services, [&](size_t begin, size_t end) {
                    return copy_scope.emit_barrier_phase(
                        begin, end, safe, rt, allow_exec_update, allow_smem, exp_fn,
                        initial_dispatch_active, force_lds_fminmax_dispatcher, &barrier_halves);
                });
        }
    }
    if (force_lds_fminmax_dispatcher)
        return structured::dispatch_body(b, rs, request, /*synchronize_lds_fminmax=*/true);
    if (allow_cfg_dispatcher && services.any() &&
        std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) { return in.is_end; })) {
        // Do this before the counted-loop prefix can narrow EXEC: portable wave services need
        // a common host barrier site, not an invocation-local structured loop body.
        if (std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
                return in.fmt == Rdna2Format::SOPP && in.opcode == 0x0a;
            })) {
            log_recompile_diagnostic(b.diagnostic, "compute-cfg-reject", "terminal",
                "reason=portable-wave-service-dispatcher-unsafe guest-barrier=1");
            return false;
        }
        return structured::dispatch_body(b, rs, request);
    }
    structured::RangeEmitter walk{b, rs, request, safe};
    const auto loop_policy =
        ir::cfg::structured_loop_policy(b.is_compute, b.is_fragment, &safe, code, dwords);
    const auto placement = ir::cfg::place_state(ins, loop_policy);   // step 6: the join phi sets
    const CountedLoop L =
        ir::cfg::counted_loop_record(ins, detect_counted_loop(ins), loop_policy).loop;
    const auto emit_postlude = [&](uint32_t exit_pc, const std::unordered_set<uint32_t>& proven) {
        return copy_scope.emit_counted_postlude(exit_pc, proven, rt, allow_exec_update, allow_smem,
                                                exp_fn);
    };
    if (const auto counted = structured::emit_counted_loop_route(walk, L, placement, emit_postlude);
        counted != structured::RouteResult::NotTaken)
        return counted == structured::RouteResult::Emitted;
    return structured::emit_general_body(walk, placement, loop_policy);
}

}   // namespace prosper::gpu
