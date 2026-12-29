// wave_counts.cpp -- MBCNT and DS_APPEND / DS_CONSUME, which count lanes of one wave.
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"

#include <algorithm>

namespace prosper::gpu::dispatcher {

void MbcntService::declare(DispatchEmission& e) {
    pending_var = e.bool_var();
    mask_var = e.bool_var();
    low_var = e.bool_var();
    write_var = e.bool_var();
    event_var = e.word_var();
    acc_var = e.word_var();
    dst_var = e.word_var();
    sum_var = e.word_var();
}

void MbcntService::reset(const DispatchEmission& e) const {
    e.b.store_function(pending_var, e.no);
    e.b.store_function(mask_var, e.no);
    e.b.store_function(low_var, e.no);
    e.b.store_function(write_var, e.no);
    e.b.store_function(event_var, e.zero);
    e.b.store_function(acc_var, e.zero);
    e.b.store_function(dst_var, e.zero);
}

bool MbcntService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& shape = e.plan.shape;
    const auto& proofs = e.plan.validity.at_pc;
    // A wave that stays together counts in its own subgroup, like the structured body.
    const bool pixel_wave = b.is_fragment && mask_gives_words(b);
    if (shape.graphics && !pixel_wave) {
        log_recompile_diagnostic(b.diagnostic, "graphics-cfg-reject", "terminal",
                                 "pc=%u reason=mbcnt-cross-lane", in.pc);
        return false;
    }
    bool operand_ok = true;
    uint32_t mask = 0;
    if (b.wave_size == 64 && in.src[0].kind == OperandKind::SGPR) {
        // Dispatcher Bool variables preserve values after a scalar overwrite by storing
        // false, so map membership is not a lifetime proof. Admit a saved SGPR mask only
        // at the exact consumer where the Wave64 MUST analysis proves its pair root live.
        const auto proof = proofs.mbcnt_mask_root.find(in.pc);
        mask = portable_mask_common_mbcnt_source(
            b, state, in, proof == proofs.mbcnt_mask_root.end() ? -1 : proof->second);
        if (!mask) return reject_cfg(b, in.pc, "mbcnt-unproven-saved-mask");
    } else {
        mask = mbcnt_source_bit(b, state, in.src[0], in.opcode == 0x366);
    }
    const uint32_t acc = operand_bits(b, state, in, in.src[1], &operand_ok);
    const auto event = services.mbcnt_event_for_pc.find(in.pc);
    if (!mask || !operand_ok ||
        (!pixel_wave && event == services.mbcnt_event_for_pc.end())) {
        const bool packet = b.is_fragment_packet();
        const char* reason = !mask         ? "packet-mbcnt-mask-state-unavailable"
                             : !operand_ok ? "packet-mbcnt-accumulator-state-unavailable"
                                           : "packet-mbcnt-event-unavailable";
        return reject_cfg(b, in.pc, packet ? reason : reason + sizeof("packet-") - 1);
    }
    if (b.native_subgroup_size || pixel_wave) {
        // The switch selector is scalar within this exact-size subgroup, so every guest
        // lane reaches the same case.  Execute the wave prefix count here and retain masked-
        // off lanes exactly as an RDNA VGPR write does, instead of dynamically selecting a
        // destination across the entire persistent register file in the common phase.
        const bool low = in.opcode == 0x365;
        const uint32_t result = pixel_wave
                                    ? b.fragment_mbcnt(mask, acc, low)
                                    : b.native_compute_mbcnt(mask, acc, low ? e.yes : e.no);
        const int dst = in.dst.value;
        const auto old = state.vreg.find(dst);
        state.vreg[dst] = b.sel(state.exec, result, old == state.vreg.end() ? e.zero : old->second);
        end_lane_slots(e, state, dst);
    } else {
        b.store_function(pending_var, e.yes);
        b.store_function(mask_var, mask);
        b.store_function(low_var, in.opcode == 0x365 ? e.yes : e.no);
        // load_state conservatively marks EXEC narrowed. Writing under the current per-lane EXEC
        // is equivalent for a known-full mask and preserves inactive VGPR lanes for divergent code.
        b.store_function(write_var, state.exec);
        b.store_function(event_var, b.uconst(event->second));
        b.store_function(acc_var, acc);
        b.store_function(dst_var, b.uconst(static_cast<uint32_t>(in.dst.value)));
    }
    return true;
}

// MBCNT common phase. Cases publish an event-tagged mask bit and accumulator, but never emit a
// barrier themselves. Every invocation—including ended waves and lanes currently at a different
// guest block—therefore executes these two barriers in identical structured control flow. Event
// tags keep contributions from different static MBCNT sites isolated if malformed/nonuniform
// scalar state ever lets waves reach different sites during the same dispatcher iteration.
void MbcntService::emit_phase(DispatchEmission& e, const WavePosition& at) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    if (services.mbcnt_event_for_pc.empty()) return;
    const uint32_t pending = b.load_function(b.t_bool, pending_var);
    const uint32_t mask = b.load_function(b.t_bool, mask_var);
    const uint32_t tag = b.ibin(Op_IAdd, b.load_function(b.t_u32, event_var), b.uconst(1));
    const uint32_t encoded =
        b.sel(pending,
              b.ibin(Op_BitwiseOr, b.ibin(Op_ShiftLeftLogical, tag, b.uconst(1)),
                     b.sel(mask, b.uconst(1), e.zero)),
              e.zero);
    b.cfg_scratch_store(b.linear_localid, encoded);
    b.barrier();

    const uint32_t low = b.load_function(b.t_bool, low_var);
    b.store_function(sum_var, e.zero);
    const uint32_t scan = b.id(), scanned = b.id();
    b.emit_selmerge(scanned);
    b.emit_condbranch(pending, scan, scanned);
    b.emit_label(scan);
    uint32_t sum = e.zero;
    const uint32_t wave_base =
        b.ibin(Op_ShiftLeftLogical, at.wave, b.uconst(b.wave_size == 32 ? 5u : 6u));
    const uint32_t half_size = std::min(32u, b.wave_size);
    for (uint32_t i = 0; i < half_size; ++i) {
        const uint32_t candidate_lane =
            b.sel(low, b.uconst(i), b.uconst(i + (b.wave_size == 64 ? 32u : 0u)));
        const uint32_t candidate = b.cfg_scratch_load(b.ibin(Op_IAdd, wave_base, candidate_lane));
        const uint32_t candidate_tag = b.ibin(Op_ShiftRightLogical, candidate, b.uconst(1));
        const uint32_t candidate_bit = b.ibin(Op_BitwiseAnd, candidate, b.uconst(1));
        const uint32_t below = b.ucmp(Op_ULessThan, candidate_lane, at.lane);
        uint32_t include = below;
        if (b.wave_size == 32) include = b.land(include, low);
        include = b.land(include, b.ucmp(Op_IEqual, candidate_tag, tag));
        sum = b.b_iadd(sum, b.sel(include, candidate_bit, e.zero));
    }
    b.store_function(sum_var, sum);
    b.emit_branch(scanned);
    b.emit_label(scanned);
    const uint32_t result =
        b.b_iadd(b.load_function(b.t_u32, acc_var), b.load_function(b.t_u32, sum_var));
    const uint32_t dst = b.load_function(b.t_u32, dst_var);
    const uint32_t write = b.land(pending, b.load_function(b.t_bool, write_var));
    store_vector_result(e, pending, write, dst, result);
    b.barrier();
}

void AppendService::declare(DispatchEmission& e) {
    pending_var = e.bool_var();
    active_var = e.bool_var();
    event_var = e.word_var();
    consume_var = e.bool_var();
    gds_var = e.bool_var();
    idx_var = e.word_var();
    dst_var = e.word_var();
    count_var = e.word_var();
}

void AppendService::reset(const DispatchEmission& e) const {
    e.b.store_function(pending_var, e.no);
    e.b.store_function(active_var, e.no);
    e.b.store_function(event_var, e.zero);
    e.b.store_function(consume_var, e.no);
    e.b.store_function(gds_var, e.no);
    e.b.store_function(idx_var, e.zero);
    e.b.store_function(dst_var, e.zero);
}

bool AppendService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& shape = e.plan.shape;
    if (shape.graphics) {
        log_recompile_diagnostic(b.diagnostic, "graphics-cfg-reject", "terminal",
                                 "pc=%u reason=gds-cross-lane", in.pc);
        return false;
    }
    const auto m0 = state.sreg.find(124);
    const auto event = services.append_event_for_pc.find(in.pc);
    if (m0 == state.sreg.end() || event == services.append_event_for_pc.end()) return false;
    if (!in.ds_gds) b.declare_lds();
    const uint32_t idx = ds_append_consume_index(b, m0->second, in.literal, in.ds_gds);
    if (b.native_subgroup_size) {
        const uint32_t result =
            in.ds_gds ? b.native_gds_append(idx, state.exec, in.opcode == 0x3d)
                      : b.native_wave_append(idx, state.exec, in.opcode == 0x3d ? e.yes : e.no);
        const int dst = in.dst.value;
        const auto old = state.vreg.find(dst);
        state.vreg[dst] = b.sel(state.exec, result, old == state.vreg.end() ? e.zero : old->second);
        end_lane_slots(e, state, dst);
    } else {
        b.store_function(pending_var, e.yes);
        b.store_function(active_var, state.exec);
        b.store_function(event_var, b.uconst(event->second));
        b.store_function(consume_var, in.opcode == 0x3d ? e.yes : e.no);
        b.store_function(gds_var, in.ds_gds ? e.yes : e.no);
        b.store_function(idx_var, idx);
        b.store_function(dst_var, b.uconst(static_cast<uint32_t>(in.dst.value)));
    }
    return true;
}

// DS_APPEND/DS_CONSUME common phase. Each wave reduces popcount(EXEC), its lane zero performs
// exactly one LDS atomic add/subtract, and the pre-op value is broadcast through the result slot.
// The event tag prevents a wave at one static append from counting another event's lanes.
void AppendService::emit_phase(DispatchEmission& e, const WavePosition& at) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& scratch = e.plan.scratch;
    if (services.append_event_for_pc.empty()) return;
    const uint32_t pending = b.load_function(b.t_bool, pending_var);
    const uint32_t active = b.load_function(b.t_bool, active_var);
    const uint32_t tag = b.ibin(Op_IAdd, b.load_function(b.t_u32, event_var), b.uconst(1));
    const uint32_t encoded =
        b.sel(pending,
              b.ibin(Op_BitwiseOr, b.ibin(Op_ShiftLeftLogical, tag, b.uconst(1)),
                     b.sel(active, b.uconst(1), e.zero)),
              e.zero);
    b.cfg_scratch_store(b.linear_localid, encoded);
    b.barrier();

    b.store_function(count_var, e.zero);
    const uint32_t scan = b.id(), scanned = b.id();
    b.emit_selmerge(scanned);
    b.emit_condbranch(pending, scan, scanned);
    b.emit_label(scan);
    uint32_t count = e.zero;
    const uint32_t wave_base =
        b.ibin(Op_ShiftLeftLogical, at.wave, b.uconst(b.wave_size == 32 ? 5u : 6u));
    for (uint32_t i = 0; i < b.wave_size; ++i) {
        const uint32_t candidate_index = b.ibin(Op_IAdd, wave_base, b.uconst(i));
        const uint32_t candidate = b.cfg_scratch_load(candidate_index);
        const uint32_t candidate_tag = b.ibin(Op_ShiftRightLogical, candidate, b.uconst(1));
        uint32_t include = b.ucmp(Op_ULessThan, candidate_index, b.uconst(b.local_count));
        include = b.land(include, b.ucmp(Op_IEqual, candidate_tag, tag));
        count =
            b.b_iadd(count, b.sel(include, b.ibin(Op_BitwiseAnd, candidate, b.uconst(1)), e.zero));
    }
    b.store_function(count_var, count);
    b.emit_branch(scanned);
    b.emit_label(scanned);
    const uint32_t is_leader = b.land(pending, b.ucmp(Op_IEqual, at.lane, e.zero));
    const uint32_t leader = b.id(), reduced = b.id();
    b.emit_selmerge(reduced);
    b.emit_condbranch(is_leader, leader, reduced);
    b.emit_label(leader);
    const uint32_t count_value = b.load_function(b.t_u32, count_var);
    const uint32_t delta = b.sel(b.load_function(b.t_bool, consume_var),
                                 b.ibin(Op_ISub, e.zero, count_value), count_value);
    const uint32_t index = b.load_function(b.t_u32, idx_var);
    uint32_t old = 0;
    if (services.has_gds_append && services.has_lds_append) {
        const uint32_t gds_block = b.id(), lds_block = b.id(), memory_merge = b.id();
        b.emit_selmerge(memory_merge);
        b.emit_condbranch(b.load_function(b.t_bool, gds_var), gds_block, lds_block);
        b.emit_label(gds_block);
        const uint32_t gds_old = b.compute_gds_atomic_rtn(Op_AtomicIAdd, index, delta);
        const uint32_t gds_end = b.cur_block;
        b.emit_branch(memory_merge);
        b.emit_label(lds_block);
        const uint32_t lds_old =
            b.lds_atomic_rtn(Op_AtomicIAdd, index, delta, false, e.yes, e.zero);
        const uint32_t lds_end = b.cur_block;
        b.emit_branch(memory_merge);
        b.emit_label(memory_merge);
        old = b.emit_phi_2way(b.t_u32, gds_old, gds_end, lds_old, lds_end);
    } else if (services.has_gds_append) {
        old = b.compute_gds_atomic_rtn(Op_AtomicIAdd, index, delta);
    } else {
        old = b.lds_atomic_rtn(Op_AtomicIAdd, index, delta, false, e.yes, e.zero);
    }
    b.cfg_scratch_store(b.ibin(Op_IAdd, b.uconst(scratch.wave_result_base), at.wave), old);
    b.emit_branch(reduced);
    b.emit_label(reduced);
    b.barrier();

    const uint32_t result =
        b.cfg_scratch_load(b.ibin(Op_IAdd, b.uconst(scratch.wave_result_base), at.wave));
    const uint32_t dst = b.load_function(b.t_u32, dst_var);
    const uint32_t write = b.land(pending, active);
    store_vector_result(e, pending, write, dst, result);
    b.barrier();
}

}   // namespace prosper::gpu::dispatcher
