// wave_votes.cpp -- the portable wave vote: one bit per lane, reduced to any().
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"

namespace prosper::gpu::dispatcher {

void WaveVoteService::declare(DispatchEmission& e) {
    pending_var = e.bool_var();
    value_var = e.bool_var();
    invert_var = e.bool_var();
    to_scc_var = e.bool_var();
    to_vcc_var = e.bool_var();
    taken_var = e.word_var();
    next_var = e.word_var();
}

void WaveVoteService::reset(const DispatchEmission& e) const {
    e.b.store_function(pending_var, e.no);
    e.b.store_function(value_var, e.no);
    e.b.store_function(invert_var, e.no);
    e.b.store_function(to_scc_var, e.no);
    e.b.store_function(to_vcc_var, e.no);
    e.b.store_function(taken_var, e.zero);
    e.b.store_function(next_var, e.zero);
}

void WaveVoteService::publish(DispatchEmission& e, uint32_t value, bool invert) const {
    auto& b = e.b;
    b.store_function(pending_var, e.yes);
    b.store_function(value_var, value);
    b.store_function(invert_var, invert ? e.yes : e.no);
}

void WaveVoteService::publish_scc(DispatchEmission& e, uint32_t value, bool invert) const {
    publish(e, value, invert);
    e.b.store_function(to_scc_var, e.yes);
}

void WaveVoteService::publish_vcc(DispatchEmission& e, uint32_t value, bool invert) const {
    publish(e, value, invert);
    e.b.store_function(to_vcc_var, e.yes);
}

void WaveVoteService::publish_branch(DispatchEmission& e, uint32_t value, bool invert,
                                     uint32_t taken, uint32_t next) const {
    auto& b = e.b;
    publish(e, value, invert);
    b.store_function(taken_var, b.uconst(taken));
    b.store_function(next_var, b.uconst(next));
}

uint32_t WaveVoteService::emit_phase(DispatchEmission& e) const {
    auto& b = e.b;
    const auto& shape = e.plan.shape;
    const auto& scratch = e.plan.scratch;
    // Publish this lane's pending vote bit and liveness. The switch merge is reached by every
    // invocation on every iteration, including lanes whose emulated wave has already ended.
    const uint32_t pending = b.load_function(b.t_bool, pending_var);
    const uint32_t vote_value = b.load_function(b.t_bool, value_var);
    const uint32_t vote_bit = b.sel(b.land(pending, vote_value), b.uconst(1), e.zero);
    const uint32_t active_bit =
        b.sel(b.load_function(b.t_bool, e.vars.active), b.uconst(2), e.zero);
    uint32_t own_flags = b.ibin(Op_BitwiseOr, vote_bit, active_bit);
    const uint32_t parked = e.vars.parked ? b.load_function(b.t_bool, e.vars.parked) : 0;
    if (parked) {   // 4: runs, and is not at a barrier
        const uint32_t runs =
            b.land(b.load_function(b.t_bool, e.vars.active), b.logical_not(parked));
        own_flags = b.ibin(Op_BitwiseOr, own_flags, b.sel(runs, b.uconst(4), e.zero));
    }
    b.cfg_scratch_store(b.linear_localid, own_flags);
    if (parked)
        b.guest_barrier();   // what a wave stored before s_barrier, wherever it stored it
    else
        b.barrier();

    const uint32_t wave_shift = b.wave_size == 32 ? 5u : 6u;
    const uint32_t wave_index =
        b.ibin(Op_ShiftRightLogical, b.linear_localid, b.uconst(wave_shift));
    const uint32_t wave_base = b.ibin(Op_ShiftLeftLogical, wave_index, b.uconst(wave_shift));
    const uint32_t lane_in_wave =
        b.ibin(Op_BitwiseAnd, b.linear_localid, b.uconst(b.wave_size - 1));

    // One lane per hardware wave reduces that wave's vote. Padding keeps every dynamic access in
    // bounds for a partial final wave; padded values are explicitly masked out.
    uint32_t wave_leader = b.id(), wave_reduced = b.id();
    const uint32_t is_wave_leader = b.ucmp(Op_IEqual, lane_in_wave, e.zero);
    b.emit_selmerge(wave_reduced);
    b.emit_condbranch(is_wave_leader, wave_leader, wave_reduced);
    b.emit_label(wave_leader);
    uint32_t wave_flags = e.zero;
    for (uint32_t lane = 0; lane < b.wave_size; ++lane) {
        const uint32_t idx = b.ibin(Op_IAdd, wave_base, b.uconst(lane));
        uint32_t flags = b.cfg_scratch_load(idx);
        if (shape.padded_lanes != b.local_count)
            flags = b.sel(b.ucmp(Op_ULessThan, idx, b.uconst(b.local_count)), flags, e.zero);
        wave_flags = b.ibin(Op_BitwiseOr, wave_flags, b.ibin(Op_BitwiseAnd, flags, b.uconst(1)));
    }
    b.cfg_scratch_store(b.ibin(Op_IAdd, b.uconst(scratch.wave_result_base), wave_index),
                        wave_flags);
    b.emit_branch(wave_reduced);
    b.emit_label(wave_reduced);

    // Lane zero also reduces workgroup liveness. This uniform dispatcher loop is what makes the
    // internal barriers legal even after one hardware wave reaches S_ENDPGM before another.
    uint32_t group_leader = b.id(), group_reduced = b.id();
    const uint32_t is_group_leader = b.ucmp(Op_IEqual, b.linear_localid, e.zero);
    b.emit_selmerge(group_reduced);
    b.emit_condbranch(is_group_leader, group_leader, group_reduced);
    b.emit_label(group_leader);
    uint32_t group_flags = e.zero;
    for (uint32_t lane = 0; lane < b.local_count; ++lane) {
        const uint32_t flags = b.cfg_scratch_load(b.uconst(lane));
        group_flags = b.ibin(Op_BitwiseOr, group_flags,
                             b.ibin(Op_BitwiseAnd, flags, b.uconst(parked ? 6u : 2u)));
    }
    b.cfg_scratch_store(b.uconst(scratch.group_active_slot), group_flags);
    b.emit_branch(group_reduced);
    b.emit_label(group_reduced);
    b.barrier();

    store_outcome(e, pending, wave_index);
    const uint32_t group = b.cfg_scratch_load(b.uconst(scratch.group_active_slot));
    if (!parked) return b.ucmp(Op_INotEqual, group, e.zero);
    // CONFIDENCE: HIGH -- S_BARRIER synchronizes the waves of a workgroup and waits only for those
    // that have not ended (ISA 70648 12.5). What the last one wrote is visible to the others: it was
    // written before the workgroup barrier above.
    const uint32_t some_run =
        b.ucmp(Op_INotEqual, b.ibin(Op_BitwiseAnd, group, b.uconst(4)), e.zero);
    b.store_function(e.vars.parked, b.land(parked, some_run));
    return b.ucmp(Op_INotEqual, b.ibin(Op_BitwiseAnd, group, b.uconst(2)), e.zero);
}

void WaveVoteService::store_outcome(DispatchEmission& e, uint32_t pending,
                                    uint32_t wave_index) const {
    auto& b = e.b;
    const auto& scratch = e.plan.scratch;
    const uint32_t wave_flags_result =
        b.cfg_scratch_load(b.ibin(Op_IAdd, b.uconst(scratch.wave_result_base), wave_index));
    const uint32_t wave_any =
        b.ucmp(Op_INotEqual, b.ibin(Op_BitwiseAnd, wave_flags_result, b.uconst(1)), e.zero);
    const uint32_t vote_condition =
        b.bsel(b.load_function(b.t_bool, invert_var), b.logical_not(wave_any), wave_any);
    const uint32_t selected_pc = b.sel(vote_condition, b.load_function(b.t_u32, taken_var),
                                       b.load_function(b.t_u32, next_var));
    const uint32_t vote_to_scc = b.load_function(b.t_bool, to_scc_var);
    const uint32_t write_scc = b.land(pending, vote_to_scc);
    b.store_function(e.vars.scc,
                     b.bsel(write_scc, vote_condition, b.load_function(b.t_bool, e.vars.scc)));
    const uint32_t vote_to_vcc = b.load_function(b.t_bool, to_vcc_var);
    const uint32_t write_vcc = b.land(pending, vote_to_vcc);
    const uint32_t compared_vcc = b.land(b.load_function(b.t_bool, e.vars.exec), vote_condition);
    b.store_function(e.vars.vcc,
                     b.bsel(write_vcc, compared_vcc, b.load_function(b.t_bool, e.vars.vcc)));
    if (const auto saved_vcc = e.vars.masks.find(106); saved_vcc != e.vars.masks.end())
        b.store_function(saved_vcc->second, b.bsel(write_vcc, compared_vcc,
                                                   b.load_function(b.t_bool, saved_vcc->second)));
    const uint32_t write_pc =
        b.land(pending, b.land(b.logical_not(vote_to_scc), b.logical_not(vote_to_vcc)));
    b.store_function(e.vars.pc, b.sel(write_pc, selected_pc, b.load_function(b.t_u32, e.vars.pc)));
}

}   // namespace prosper::gpu::dispatcher
