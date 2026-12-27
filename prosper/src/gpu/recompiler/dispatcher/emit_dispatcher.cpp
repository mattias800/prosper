// emit_dispatcher.cpp -- the state machine that runs a divergent CFG exactly.
//
// Plan first, then emit: a loop around a switch, one case per dispatch group, and after the switch
// the common phases that need every lane.
#include "gpu/recompiler/dispatcher/unused_scalars.hpp"
#include "gpu/recompiler/rdna2_diagnostic_attempt.hpp"
#include "gpu/recompiler/dispatcher/dispatch_case.hpp"
#include "gpu/recompiler/dispatcher/dispatch_emission.hpp"
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/dispatcher/service_recognizers.hpp"
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/dispatcher/shadow/dispatch_fact_census.hpp"
#include "gpu/recompiler/dispatcher/structured_groups.hpp"
#include "gpu/recompiler/dispatcher/trip_bound.hpp"
#include "gpu/recompiler/fragment_packet_definedness.hpp"
#include "gpu/recompiler/fragment_packet_mask_requirements.hpp"
#include "gpu/recompiler/ir/cfg/exec_relation_consumer.hpp"
#include "gpu/recompiler/ir/cfg/service_census.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_barrier_mask_halves.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_dpp_quad_or.hpp"
#include "gpu/recompiler/rdna2_dpp_row_shr.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"
#include "gpu/recompiler/rdna2_portable_mask_dispatch.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace prosper::gpu::dispatcher {
namespace {

bool packet_requirements_match(const SpirvCompute& b, const DispatchRequest& request) {
    const auto* packet_masks = request.packet_masks;
    return !packet_masks ||
           (b.is_fragment_packet() && !request.initial_active && packet_masks->rejection.empty() &&
            packet_masks->source_words && packet_masks->source_words->data() == request.code &&
            packet_masks->source_words->size() == request.dwords);
}

// Marks the S_BCNT1_I32_B64 sites that a merged-NGG region without any branch may reduce in place.
void allow_uniform_ngg_reductions(SpirvCompute& b, const std::vector<Rdna2Inst>& ins) {
    if (b.ngg_workgroup_shell && b.is_compute && b.local_count == 64 &&
        std::all_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
            if (in.is_end) return true;
            if (in.fmt == Rdna2Format::SOPP &&
                ((in.opcode >= 0x02u && in.opcode <= 0x09u) || in.opcode == 0x12u))
                return false;
            if (in.fmt == Rdna2Format::SOP1 && in.opcode >= kSop1OpcodeSetpcB64 &&
                in.opcode <= kSop1OpcodeRfeB64)
                return false;
            return in.fmt != Rdna2Format::SOPK ||
                   (in.opcode != kSopkOpcodeCallB64 && in.opcode != kSopkOpcodeSubvectorLoopBegin &&
                    in.opcode != kSopkOpcodeSubvectorLoopEnd);
        })) {
        // This entire barrier-free phase follows one uniform dispatcher route. A direct LDS
        // reduction inside a case is legal here; a region with any possible guest edge keeps the
        // existing refusal because different lanes could reach its barriers at different times.
        for (const auto& in : ins)
            if (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeBcnt1I32B64)
                b.ngg_uniform_wave_reduction_pcs.insert(in.pc);
    }
}

// Gives a merged-NGG phase its entry VCC mask when the previous phase left VCC as scalar data.
// This is the one thing that emits before the plan.
void rebuild_entry_vcc(SpirvCompute& b, RegState& initial) {
    if (b.ngg_workgroup_shell && b.is_compute && b.wave_size == 64 && !initial.vcc &&
        initial.terminal_wave64_scalar_words.contains(106) &&
        initial.terminal_wave64_scalar_words.contains(107) && initial.sreg.contains(106) &&
        initial.sreg.contains(107)) {
        // A barrier does not erase the architectural VCC bits. The preceding CFG phase proved
        // both physical words are scalar data on every terminal path; reconstruct this lane's
        // mask bit instead of propagating a missing Bool-domain value. Confined to the merged-NGG
        // workgroup shell, whose launch ABI ngg_subgroup_abi admits.
        const uint32_t lane = b.ibin(Op_BitwiseAnd, b.guest_lane_id(), b.uconst(63));
        const uint32_t word = b.sel(b.ucmp(Op_UGreaterThanEqual, lane, b.uconst(32)),
                                    initial.sreg.at(107), initial.sreg.at(106));
        const uint32_t bit =
            b.ibin(Op_BitwiseAnd,
                   b.ibin(Op_ShiftRightLogical, word, b.ibin(Op_BitwiseAnd, lane, b.uconst(31))),
                   b.uconst(1));
        initial.vcc = b.ucmp(Op_INotEqual, bit, b.uconst(0));
    }
}

// Everything the plan decides about register state, once the blocks are known.
bool plan_state(SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                const ServiceRecognizers& recognize, const CrossLaneServices& services,
                DispatchPlan& plan) {
    plan.entry_m0 = plan_entry_m0_tokens(request.ins, initial, plan.blocks);
    const bool solved =
        plan_facts(b, request, initial, recognize, services.quad_or, services.raw_masks, plan);
    shadow::observe_plan_facts(b, request, initial, plan, solved);
    if (!solved) return false;
    plan.saved_mask_pairs =
        plan_saved_mask_pair_events(b, request.ins, recognize, plan.validity.at_pc);
    plan.groups =
        plan_groups(b, request.ins, initial, recognize, services.quad_or, services.raw_masks, plan);
    plan.addtid_slots = plan_addtid_slots(b, request.ins, plan);
    return plan_mask_storage(b, request.ins, initial, plan);
}

void prove_phase_end(const DispatchEmission& e, RegState& state) {
    state.phase_end_proof = {};
    const auto end = e.plan.blocks.block_for_pc.find(e.plan.shape.end_pc);
    if (!e.plan.validity.from_analysis || end == e.plan.blocks.block_for_pc.end()) return;
    const EntryValidity* known = e.plan.validity.at(end->second);
    if (!known) return;
    if (!known->missing_scalars.contains(kRelayedScc)) state.phase_end_proof.scc = state.scc;
    for (const auto& slot : known->defined_slots) {
        // With a dword variable beside it, an untyped slot may have its value there.
        if (known->untyped_slots.contains(slot) && e.vars.lane_words.contains(slot)) continue;
        const auto lanes = state.vgpr_lane_mask_slots.find(slot.first);
        if (lanes == state.vgpr_lane_mask_slots.end()) continue;
        if (const auto value = lanes->second.find(slot.second); value != lanes->second.end())
            state.phase_end_proof.mask_slots.emplace(slot, value->second);
    }
}

// Hands the caller the final emulated state. Graphics exports are emitted in their exact cases,
// while any post-body bookkeeping still sees this invocation's final register values.
void publish_terminal_state(DispatchEmission& e) {
    const auto& request = e.request;
    const auto& shape = e.plan.shape;
    const auto& blocks = e.plan.blocks;
    const auto& groups = e.plan.groups;
    const auto& storage = e.plan.storage;
    auto& initial = e.initial;
    initial = load_state(e);
    if (const auto terminal = blocks.block_for_pc.find(shape.end_pc);
        terminal != blocks.block_for_pc.end() && groups.scalar_reachable[terminal->second]) {
        initial.sreg_written = groups.scalar_may_write_in[terminal->second];
        for (int reg : initial.sreg_written) initial.sreg_input.erase(reg);
    }
    prove_phase_end(e, initial);
    initial.invalidated_vgpr_lane_slots = storage.terminal_invalidated_vgpr_lane_slots;
    if (shape.barrier_half_phase) {
        const auto terminal = blocks.block_for_pc.find(shape.end_pc);
        if (e.plan.validity.barrier_handoff)
            request.barrier_halves->finish_phase(request.ins, e.plan.tags.terminal_mask_half_slots,
                                                 *e.plan.validity.barrier_handoff,
                                                 e.plan.tags.at(terminal->second)->slot_domains);
    }
    // sreg_srt is path-sensitive SSA provenance without dispatcher function variables, and an ADDTID
    // slot's variable (AddtidSlots) is read by the region's own cases only. Not reconstructing them across a phase is intentional and fail-closed: a later
    // descriptor/LDS consumer rejects instead of reviving provenance from an arbitrary path.
    if (shape.proven_wave32_masks) {
        const auto end_block = blocks.block_for_pc.find(shape.end_pc);
        const BlockTags* tags =
            end_block == blocks.block_for_pc.end() ? nullptr : e.plan.tags.at(end_block->second);
        if (end_block != blocks.block_for_pc.end() && (!tags || !tags->mask_words.contains(106))) {
            initial.vcc = 0;
            initial.sreg_bool.erase(106);
            initial.sreg_bool_narrowed.erase(106);
            initial.sreg_bool_b32.erase(106);
        }
    }
}

bool emit_loop(DispatchEmission& e, CrossLaneServices& services, const TripBound& trip_bound,
               ir::cfg::ServiceObservation& observation) {
    auto& b = e.b;
    b.dispatcher_region_emitted = true;
    b.lost_scalars.dispatchers.push_back(
        {e.plan.groups.dispatch_for_block.front(), e.vars.active, 0,
         std::vector<LostScalarWords::Case>(e.plan.groups.blocks.size())});
    if (const auto groups = plan_structured_groups(e, trip_bound);
        record_region_form(groups.form), groups.form.structured())
        return emit_structured_groups(e, services, observation, groups);
    const size_t case_count = e.plan.groups.blocks.size();
    const uint32_t loop_header = b.id(), switch_header = b.id(), switch_merge = b.id();
    const uint32_t loop_continue = b.id(), loop_merge = b.id(), fallback = b.id();
    std::vector<uint32_t> labels(case_count);
    std::vector<std::pair<uint32_t, uint32_t>> switch_cases;
    for (uint32_t i = 0; i < case_count; ++i) {
        labels[i] = b.id();
        switch_cases.emplace_back(i, labels[i]);
    }
    b.emit_branch(loop_header);
    b.emit_label(loop_header);
    // Every live hardware wave executes one guest basic block per dispatcher iteration. Inactive
    // invocations remain in the loop as synchronization participants until all waves finish.
    services.reset(e);
    b.emit_loopmerge(loop_merge, loop_continue);
    b.emit_branch(switch_header);
    b.emit_label(switch_header);
    // A parked wave takes no case either, but stays active: the default case ends an invocation.
    const uint32_t parked_case = e.vars.parked ? b.id() : 0;
    if (parked_case) switch_cases.emplace_back(static_cast<uint32_t>(case_count), parked_case);
    uint32_t next = b.load_function(b.t_u32, e.vars.pc);
    if (parked_case)
        next = b.sel(b.load_function(b.t_bool, e.vars.parked),
                     b.uconst(static_cast<uint32_t>(case_count)), next);
    const uint32_t selector =
        b.sel(b.load_function(b.t_bool, e.vars.active), next, b.uconst(UINT32_MAX));
    b.emit_selmerge(switch_merge);
    b.emit_switch(selector, fallback, switch_cases);
    if (parked_case) {
        b.emit_label(parked_case);
        b.emit_branch(switch_merge);
    }

    if (!emit_cases(e, services, observation, labels, switch_merge)) return false;
    b.emit_label(fallback);
    b.store_function(e.vars.active, e.no);
    b.emit_branch(switch_merge);
    b.emit_label(switch_merge);
    b.emit_branch(loop_continue);
    b.emit_label(loop_continue);

    if (!services.emit_subgroup_phases(e)) return false;
    uint32_t keep_going = 0;
    if (e.plan.shape.direct_dispatch) {
        // Native wave operations and votes were already resolved in the selected case.  PC and
        // ACTIVE are scalar guest-wave state, so every invocation in this exact-size subgroup has
        // the same value; another subgroup in the workgroup may still leave independently because
        // this path contains no workgroup barriers.
        keep_going = b.load_function(b.t_bool, e.vars.active);
    } else if (!services.emit_workgroup_phases(e, keep_going)) {
        return false;
    }
    b.emit_condbranch(trip_bound.apply(e, keep_going), loop_header, loop_merge);
    b.emit_label(loop_merge);
    return true;
}

// Every refusal has a name: the step that returns false without one is reported with the instruction
// it had reached (the first of the region when no case was being emitted).
class NamedRefusal {
public:
    NamedRefusal(SpirvCompute& b, const std::vector<Rdna2Inst>& ins)
        : b_(b), before_(pending_reject_reason(b.diagnostic.program_address)) {
        b.dispatcher_pc = ins.empty() ? 0u : ins.front().pc;
    }
    NamedRefusal(const NamedRefusal&) = delete;
    NamedRefusal& operator=(const NamedRefusal&) = delete;
    ~NamedRefusal() {
        if (!emitted && pending_reject_reason(b_.diagnostic.program_address) == before_)
            reject_cfg(b_, b_.dispatcher_pc, "no-reason-given");
    }
    bool emitted = false;

private:
    SpirvCompute& b_;
    std::string before_;
};

}   // namespace
}   // namespace prosper::gpu::dispatcher

namespace prosper::gpu {

bool emit_cfg_state_machine(
    SpirvCompute& b, RegState& initial, const std::vector<Rdna2Inst>& guest_ins,
    const std::unordered_set<uint32_t>& safe, const ShaderResourceTable* rt, bool allow_exec_update,
    bool allow_smem, const std::function<bool(RegState&, const Rdna2Inst&)>& exp_fn,
    const uint32_t* code, size_t dwords, uint32_t initial_active, bool synchronize_lds_fminmax,
    const std::function<int(RegState&, const Rdna2Inst&)>& packet_instruction,
    PacketVgprDefinedness* packet_definedness, const FragmentPacketMaskRequirements* packet_masks,
    NativeBarrierHalfProof* barrier_halves) {
    b.dispatcher_entered = true;
    dispatcher::NamedRefusal refusal(b, guest_ins);
    const auto useful = b.without_unused_scalars
                            ? dispatcher::without_unused_scalars(guest_ins, b.wave_size)
                            : std::nullopt;
    const std::vector<Rdna2Inst>& ins = useful ? *useful : guest_ins;
    ir::cfg::ExecRelationScope exec_relations(b);
    // A pixel or vertex dispatcher drops the `safe` branches (ServiceRecognizers::linearized_branch),
    // an index waterfall's back edge among them; the compute one takes that edge.
    const bool drops_safe = !b.has_workgroup_execution() && (b.is_fragment || b.is_vertex);
    const LinearizedWaterfalls waterfalls(b, ins,
                                          drops_safe ? safe : std::unordered_set<uint32_t>{});
    prepare_ngg_row_source_proof(b, initial, ins);
    PortableMaskHalfEntryScope half_entry_scope(b, initial_active);
    PortableMaskHalfBodyScope half_scope(b, initial, ins);
    dispatcher::DispatchPlan plan;
    auto& shape = plan.shape;
    const dispatcher::DispatchRequest request{ins,
                                              safe,
                                              rt,
                                              allow_exec_update,
                                              allow_smem,
                                              exp_fn,
                                              code,
                                              dwords,
                                              initial_active,
                                              synchronize_lds_fminmax,
                                              packet_instruction,
                                              packet_definedness,
                                              packet_masks,
                                              barrier_halves};
    shape.barrier_half_phase =
        barrier_halves && barrier_halves->begin_phase(b, ins, code, dwords, initial_active);
    initialize_saved_mask_word_proof(b, ins, code, dwords, initial_active, &initial);
    const SavedMaskDispatcherScope saved_mask_dispatcher_scope(b, initial_active);
    shape.graphics = !b.has_workgroup_execution() && (b.is_fragment || b.is_vertex);
    if ((!b.has_workgroup_execution() && !shape.graphics) || ins.empty()) return false;
    ComputeDppQuadOrService quad_or;
    if (!quad_or.prepare(b, initial, ins, code, dwords, initial_active))
        return dispatcher::reject_cfg(b, ins.front().pc, quad_or.rejection());
    if (!dispatcher::packet_requirements_match(b, request))
        return dispatcher::reject_cfg(b, ins.front().pc,
                                      "packet-mask-program-requirements-mismatch");
    dispatcher::allow_uniform_ngg_reductions(b, ins);
    dispatcher::rebuild_entry_vcc(b, initial);
    shape.proven_wave32_masks =
        b.allow_b32_masks && (b.is_fragment || (b.is_compute && b.wave_size == 32));
    const dispatcher::ServiceRecognizers recognize{b, shape.graphics ? &safe : nullptr,
                                                   shape.proven_wave32_masks, initial_active};
    if (!dispatcher::plan_shape(b, request, quad_or.present(), shape)) return false;
    PacketRawMasks packet_raw_masks(b, ins);
    if (!dispatcher::plan_services(b, request, shape, recognize, quad_or, packet_raw_masks,
                                   plan.services))
        return false;
    plan.scratch = dispatcher::plan_scratch(b, shape, plan.services, packet_definedness != nullptr);
    if (packet_definedness)
        packet_definedness->peer_scratch_base = plan.scratch.group_active_slot + 1;
    // Declared before the rest of the plan. A later refusal may fall back to the structured
    // emitter with this builder, and that module then keeps the unused variable.
    if (b.has_workgroup_execution() && !shape.direct_dispatch &&
        !b.declare_cfg_scratch(plan.scratch.raw_mask_result_base +
                               (packet_raw_masks.sites.empty() ? 0u : 2u)))
        return dispatcher::reject_cfg(b, ins.front().pc, "cfg-scratch-too-small");
    plan.registers.static_mask_keys = dispatcher::find_static_mask_keys(ins, initial, shape);
    dispatcher::plan_registers(b, request, initial, shape, plan.registers);
    plan.blocks =
        dispatcher::plan_blocks(b, request, shape, plan.services, recognize, plan.registers);
    if (plan.blocks.starts.empty()) return false;
    ir::cfg::ServiceObservation observation(ins,
                                            {true, &plan.services.service_pcs,
                                             shape.graphics ? &safe : nullptr,
                                             &plan.services.lockstep_pcs},
                                            packet_raw_masks.sites.size());
    dispatcher::CrossLaneServices services{quad_or, packet_raw_masks};
    if (!dispatcher::plan_state(b, request, initial, recognize, services, plan)) return false;

    // The plan is complete. From here on it is only read.
    dispatcher::DispatchEmission e(b, initial, request, plan, recognize);
    e.vars.declare(e);
    dispatcher::TripBound trip_bound;
    trip_bound.declare(e);
    services.declare(e);
    e.zero = b.uconst(0);
    e.no = b.bfalse();
    e.yes = b.btrue();
    if (!e.vars.initialize(e)) return false;
    services.initialize(e);
    if (!dispatcher::emit_loop(e, services, trip_bound, observation)) return false;
    b.lost_scalars.dispatchers.back().end = b.code.size() - b.function_var_insert;
    dispatcher::publish_terminal_state(e);
    refusal.emitted = true;
    return true;
}

}   // namespace prosper::gpu
