// rdna2_emit_cfg.cpp -- emit_body: prepares the proofs a body needs, then tries the ways to emit its
// control flow. The CFG dispatcher is dispatcher/; the structured emitters are structured/.
#include "gpu/memory/guest_memory_table.hpp"
#include "gpu/recompiler/ir/cfg/exec_relation_consumer.hpp"
#include "gpu/recompiler/ir/cfg/state_placement.hpp"
#include "gpu/recompiler/ir/cfg/structured_loop_cursor.hpp"
#include "gpu/recompiler/rdna2_barrier_mask_halves.hpp"
#include "gpu/recompiler/rdna2_cfg_barrier_phases.hpp"
#include "gpu/recompiler/rdna2_cfg_pcrel_tables.hpp"
#include "gpu/recompiler/rdna2_cfg_scalar_merge.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_compute_quad_init.hpp"
#include "gpu/recompiler/rdna2_copy_continuation.hpp"
#include "gpu/recompiler/rdna2_dead_wave_masks.hpp"
#include "gpu/recompiler/rdna2_dpp_row_shr.hpp"
#include "gpu/recompiler/rdna2_local_vcc_data.hpp"
#include "gpu/recompiler/rdna2_native_parameter_base.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include "gpu/recompiler/rdna2_relative_vgpr_source.hpp"
#include "gpu/recompiler/rdna2_structured_mask_reductions.hpp"
#include "gpu/recompiler/rdna2_address_loads.hpp"
#include "gpu/recompiler/rdna2_table_load_reach.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/smem_x16_descriptor_proof.hpp"
#include "gpu/recompiler/slow_translation_note.hpp"
#include "gpu/recompiler/structured/body_request.hpp"
#include "gpu/recompiler/structured/routes.hpp"

#include <algorithm>
#include <functional>
#include <unordered_set>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {

bool has_guest_barrier(const std::vector<Rdna2Inst>& ins) {
    return std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
        return in.fmt == Rdna2Format::SOPP && in.opcode == 0x0a;
    });
}

}   // namespace

void prepare_body_proofs(SpirvCompute& b, RegState& rs, const std::vector<Rdna2Inst>& ins,
                         const ShaderResourceTable* rt, const uint32_t* code, size_t dwords) {
    rs.max_vgpr = std::max(rs.max_vgpr, allocated_vgpr_max(ins, b.allocated_vgprs));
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
    seed_smem_pointer_provenance(rs, ins, b.wave_size);
    if (!rs.smem_x2_descriptor_fragment_analysis_done) {
        rs.smem_x2_descriptor_fragment_loads =
            proven_smem_x2_descriptor_fragment_loads(ins, rt, b.wave_size);
        rs.smem_x2_descriptor_fragment_analysis_done = true;
    }
    if (rt && !rs.loads_by_address && guest_table_resource(*rt, GuestTableResource::Directory))
        rs.loads_by_address =
            unresolved_address_loads(address_loads(ins), *rt, rs.smem_x2_descriptor_fragment_loads);
    rs.chosen_buffer_reads = b.chosen_buffer_reads;
    // Fold PC-relative embedded-table loads (s_getpc_b64-built V#s) before the walk — emit_alu's
    // SMEM/MUBUF/SOP1 handlers consult the proven table maps (#273/#1054).
    if (code && rs.pcrel_tables_code != code) {
        rs.pcrel_tables_code = code;
        PcrelTables tables = detect_pcrel_tables(ins, code, dwords);
        rs.mubuf_pcrel_tables = std::move(tables.mubuf);
        rs.smem_pcrel_tables = std::move(tables.smem);
        rs.mtbuf_pcrel_tables = std::move(tables.mtbuf);
        rs.pcrel_address_pcs = std::move(tables.address_pcs);
    }
}

// Emits one instruction body for every stage. The routes are tried in order: programs only the
// dispatcher can hold, barrier phases, one counted loop, then the general choice in
// structured/body_route.cpp. A loop-free stream is walked straight through. `exp_fn` handles an EXP
// instruction per stage (compute: reject; fragment: MRT color; vertex: POS/PARAM). Returns false if
// any instruction is unsupported. allow_exec_update / allow_smem match the stage's emit_alu flags.
bool emit_body(SpirvCompute& b, RegState& rs, const std::vector<Rdna2Inst>& ins,
               const std::unordered_set<uint32_t>& safe, const ShaderResourceTable* rt,
               bool allow_exec_update, bool allow_smem,
               const std::function<bool(RegState&, const Rdna2Inst&)>& exp_fn, const uint32_t* code,
               size_t dwords, const std::unordered_set<uint32_t>* inherited_dead_masks,
               bool allow_cfg_dispatcher, uint32_t initial_dispatch_active,
               bool force_barrier_phases, bool force_lds_fminmax_dispatcher) {
    SlowTranslationNote::pass(ins.size());
    if (!native_parameter_base_region(b, ins)) return false;
    // code/dwords: raw stream for forward-if target checks; inherited_dead_masks keeps
    // whole-shader liveness valid when a barrier-separated body is compiled in phases.
    ir::cfg::ExecRelationScope exec_relations(b);
    prepare_ngg_row_source_proof(b, rs, ins);
    SavedMaskCopyBodyScope copy_scope(b, rs, ins, code, dwords, initial_dispatch_active);
    PortableMaskHalfBodyScope half_scope(b, rs, ins);
    prepare_body_proofs(b, rs, ins, rt, code, dwords);
    if (b.is_compute && b.allocated_vgprs && allocated_relative_write_needs_dispatcher(ins)) {
        // Relative reads observe padding words outside the static structured-join inventory.
        // Retain normal body proofs above; the dispatcher carries the full declared bank.
        if (!allow_cfg_dispatcher) return false;
        return emit_cfg_state_machine(b, rs, ins, safe, rt, allow_exec_update, allow_smem, exp_fn,
                                      code, dwords, initial_dispatch_active,
                                      force_lds_fminmax_dispatcher);
    }
    // The dispatcher's exchange has no place for the guest's own barriers, nor for a body that is
    // emitted in the phases between them. A host subgroup that is the guest wave needs no exchange:
    // the DPP route shuffles.
    const bool exchange = allow_cfg_dispatcher && !has_guest_barrier(ins);
    if (b.is_compute && (exchange || b.native_subgroup_size != b.wave_size) &&
        std::any_of(ins.begin(), ins.end(), compute_dpp_quad_or)) {
        if (!exchange) {
            log_recompile_diagnostic(b.diagnostic, "compute-cfg-reject", "terminal",
                                     "reason=dpp-quad-or-with-barrier");
            return false;
        }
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
    if (std::exchange(b.whole_body_dispatcher, false))
        return structured::dispatch_body(b, rs, request, force_lds_fminmax_dispatcher);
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
        if (has_guest_barrier(ins)) {
            log_recompile_diagnostic(b.diagnostic, "compute-cfg-reject", "terminal",
                "reason=portable-wave-service-dispatcher-unsafe guest-barrier=1");
            return false;
        }
        return structured::dispatch_body(b, rs, request);
    }
    const LinearizedWaterfalls waterfalls(b, ins, safe);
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
