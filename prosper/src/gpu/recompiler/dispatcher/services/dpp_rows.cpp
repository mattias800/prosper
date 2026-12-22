// dpp_rows.cpp -- DPP operations that read another lane of the same 16-lane row.
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_dpp_row_ror8.hpp"
#include "gpu/recompiler/rdna2_dpp_row_shr.hpp"

namespace prosper::gpu::dispatcher {

void FragmentDppMinRowShrService::declare(DispatchEmission& e) {
    present = !e.plan.services.fragment_dpp_min_row_shr_pcs.empty();
    if (!present) return;
    pending_var = e.bool_var();
    active_var = e.bool_var();
    source_var = e.word_var();
    amount_var = e.word_var();
    dst_var = e.word_var();
    event_var = e.word_var();
}

void FragmentDppMinRowShrService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(source_var, e.zero);
    e.b.store_function(amount_var, e.zero);
    e.b.store_function(dst_var, e.zero);
    e.b.store_function(event_var, e.zero);
}

void FragmentDppMinRowShrService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(active_var, e.no);
    e.b.store_function(event_var, e.zero);
}

bool FragmentDppMinRowShrService::publish(DispatchEmission& e, RegState& state,
                                          const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& recognize = e.recognize;
    if (!recognize.fragment_dpp_min_row_shr(in))
        return reject_cfg(b, in.pc, "dpp-min-row-shr-contract");
    const auto event = services.fragment_dpp_min_event_for_pc.find(in.pc);
    if (event == services.fragment_dpp_min_event_for_pc.end())
        return reject_cfg(b, in.pc, "dpp-min-row-shr-event");
    const auto source = state.vreg.find(in.src[0].value);
    b.store_function(pending_var, e.yes);
    b.store_function(active_var, state.exec);
    b.store_function(source_var, source == state.vreg.end() ? e.zero : source->second);
    b.store_function(amount_var, b.uconst(static_cast<uint32_t>(in.dpp_ctrl - 0x110u)));
    b.store_function(dst_var, b.uconst(static_cast<uint32_t>(in.dst.value)));
    b.store_function(event_var, b.uconst(event->second));
    return true;
}

// Fragment DPP V_MIN_U32 common phase. A graphics dispatcher's PC is lane-local, so a source
// lane is eligible only when it published this same static DPP event and its EXEC bit is active.
// The source's event tag is shuffled beside its value and compared with the destination tag. The
// unbounded ROW_SHR contract disables out-of-row/inactive-source lanes and preserves VDST;
// active destination lanes reduce the shifted neighbor with their unchanged local value.
bool FragmentDppMinRowShrService::emit_phase(DispatchEmission& e) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    if (!present) return true;
    const uint32_t pending = b.load_function(b.t_bool, pending_var);
    const uint32_t active = b.load_function(b.t_bool, active_var);
    const uint32_t source = b.load_function(b.t_u32, source_var);
    uint32_t valid_source = 0;
    const uint32_t shifted = b.subgroup_row_shr_dynamic(
        source, b.land(pending, active), b.load_function(b.t_u32, amount_var),
        b.load_function(b.t_u32, event_var), &valid_source);
    const uint32_t result = b.uext2(Glsl_UMin, shifted, source);
    const uint32_t write = b.land(b.land(pending, active), valid_source);
    const uint32_t dst = b.load_function(b.t_u32, dst_var);
    for (int reg : services.fragment_dpp_min_row_shr_dsts) {
        const auto kv = e.vars.vgprs.find(reg);
        if (kv == e.vars.vgprs.end()) return reject_cfg(b, 0, "missing-dpp-min-row-shr-dst");
        const uint32_t selected =
            b.land(write, b.ucmp(Op_IEqual, dst, b.uconst(static_cast<uint32_t>(reg))));
        const uint32_t old = b.load_function(b.t_u32, kv->second);
        b.store_function(kv->second, b.sel(selected, result, old));
    }
    // A physical VGPR definition ends scalar lane-spill lifetimes even when EXEC suppresses
    // this lane's data write, matching predicate_write and the DS_SWIZZLE common phase above.
    for (const auto& kv : e.vars.lane_words) {
        if (!services.fragment_dpp_min_row_shr_dsts.contains(kv.first.first)) continue;
        const uint32_t selected = b.land(
            pending, b.ucmp(Op_IEqual, dst, b.uconst(static_cast<uint32_t>(kv.first.first))));
        const uint32_t old = b.load_function(b.t_u32, kv.second);
        b.store_function(kv.second, b.sel(selected, e.zero, old));
    }
    for (const auto& kv : e.vars.lane_masks) {
        if (!services.fragment_dpp_min_row_shr_dsts.contains(kv.first.first)) continue;
        const uint32_t selected = b.land(
            pending, b.ucmp(Op_IEqual, dst, b.uconst(static_cast<uint32_t>(kv.first.first))));
        const uint32_t old = b.load_function(b.t_bool, kv.second);
        b.store_function(kv.second, b.bsel(selected, e.no, old));
    }
    return true;
}

void DppRowShrService::declare(DispatchEmission& e) {
    present = e.plan.services.has_portable_compute_dpp_row_shr;
    if (!present) return;
    pending_var = e.bool_var();
    active_var = e.bool_var();
    source_var = e.word_var();
    amount_var = e.word_var();
    dst_var = e.word_var();
    event_var = e.word_var();
    if (e.plan.services.has_compute_dpp_row_maximum) maximum_var = e.bool_var();
    if (e.plan.services.has_compute_dpp_row_or) or_var = e.bool_var();
}

void DppRowShrService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(source_var, e.zero);
    e.b.store_function(amount_var, e.zero);
    e.b.store_function(dst_var, e.zero);
    e.b.store_function(event_var, e.zero);
    if (maximum_var) e.b.store_function(maximum_var, e.no);
    if (or_var) e.b.store_function(or_var, e.no);
}

void DppRowShrService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(active_var, e.no);
    e.b.store_function(event_var, e.zero);
    if (maximum_var) e.b.store_function(maximum_var, e.no);
    if (or_var) e.b.store_function(or_var, e.no);
}

bool DppRowShrService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& recognize = e.recognize;
    if (!recognize.compute_dpp_row_shr(in)) return reject_cfg(b, in.pc, "dpp-add-row-shr-contract");
    const auto event = services.compute_dpp_row_shr_event_for_pc.find(in.pc);
    if (event == services.compute_dpp_row_shr_event_for_pc.end())
        return reject_cfg(b, in.pc, "dpp-add-row-shr-event");
    const int dst = in.dst.value;
    const bool maximum = is_inplace_vmax_u32_dpp_row_shr(in);
    const bool unbounded_or = is_inplace_vor_b32_dpp_row_shr(in);
    const bool bounded_or = is_vor_b32_dpp_row_shr_bounded(in);
    const bool bitwise_or = unbounded_or || bounded_or;
    const bool bounded = is_vadd_nc_u32_dpp_row_shr_bounded(in) || bounded_or;
    const auto source = state.vreg.find(bounded ? in.src[0].value : dst);
    uint32_t source_value = source == state.vreg.end() ? e.zero : source->second;
    if ((maximum || unbounded_or || b.ngg_workgroup_shell) &&
        !resolve_compute_dpp_row_source(b, state, in, b.ngg_ordinary_row_sources, source_value))
        return reject_cfg(b, in.pc,
                          maximum      ? "dpp-row-max-source-unresolved"
                          : bitwise_or ? "dpp-row-or-source-unresolved"
                                       : "dpp-row-add-source-unresolved");
    const auto previous_destination = state.vreg.find(dst);
    const uint32_t old_destination =
        previous_destination == state.vreg.end() ? e.zero : previous_destination->second;
    const uint32_t amount = b.uconst(bounded ? 0x100u | static_cast<uint32_t>(in.dpp_ctrl - 0x110u)
                                             : static_cast<uint32_t>(in.dpp_ctrl - 0x110u));
    if (b.native_subgroup_size) {
        // One exact native subgroup is one guest wave, and the scalar dispatcher selector
        // is subgroup-uniform. The source EXEC bit still matters: FI=0/BOUND_CTRL=0
        // disables a destination whose shifted source lane is inactive.
        uint32_t valid_source = 0;
        const uint32_t shifted = b.subgroup_row_shr_dynamic(
            source_value, state.exec,
            bounded ? b.uconst(static_cast<uint32_t>(in.dpp_ctrl - 0x110u)) : amount, 0,
            &valid_source);
        // The 0x100 bit is this emitter's BOUND_CTRL marker, not a shift amount.
        // Bounded DPP adds zero for an unavailable source but still writes VDST;
        // the ordinary unbounded path retains its existing validity rule.
        const uint32_t result =
            maximum ? b.uext2(Glsl_UMax, source_value, shifted)
                    : b.ibin(bitwise_or ? Op_BitwiseOr : Op_IAdd, source_value,
                             bounded ? b.sel(valid_source, shifted, e.zero) : shifted);
        state.vreg[dst] =
            b.sel(bounded ? state.exec : b.land(state.exec, valid_source), result, old_destination);
        end_lane_slots(e, state, dst);
    } else {
        b.store_function(pending_var, e.yes);
        b.store_function(active_var, state.exec);
        b.store_function(source_var, source_value);
        b.store_function(amount_var, amount);
        b.store_function(dst_var, b.uconst(static_cast<uint32_t>(dst)));
        b.store_function(event_var, b.uconst(event->second));
        if (maximum_var) b.store_function(maximum_var, maximum ? e.yes : e.no);
        if (or_var) b.store_function(or_var, bitwise_or ? e.yes : e.no);
    }
    return true;
}

// Every invocation, including completed waves, reaches this event-isolated ROW_SHR phase.
bool DppRowShrService::emit_phase(DispatchEmission& e) const {
    if (!present) return true;
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& scratch = e.plan.scratch;
    if (!emit_portable_compute_dpp_row_shr_phase(b,
                                                 {pending_var, active_var, source_var, amount_var,
                                                  dst_var, event_var, maximum_var, or_var},
                                                 scratch.dpp_value_base, scratch.dpp_metadata_base,
                                                 services.compute_dpp_row_shr_dsts, e.vars.vgprs,
                                                 e.vars.lane_words, e.vars.lane_masks))
        return reject_cfg(b, 0, "missing-dpp-row-shr-dst");
    return true;
}

void DppRowRor8Service::declare(DispatchEmission& e) {
    present = e.plan.services.has_portable_compute_dpp_ror8;
    if (!present) return;
    pending_var = e.bool_var();
    active_var = e.bool_var();
    src0_var = e.word_var();
    src1_var = e.word_var();
    op_var = e.word_var();
    dst_var = e.word_var();
    event_var = e.word_var();
}

void DppRowRor8Service::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(src0_var, e.zero);
    e.b.store_function(src1_var, e.zero);
    e.b.store_function(op_var, e.zero);
    e.b.store_function(dst_var, e.zero);
    e.b.store_function(event_var, e.zero);
}

void DppRowRor8Service::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(active_var, e.no);
    e.b.store_function(event_var, e.zero);
}

bool DppRowRor8Service::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& recognize = e.recognize;
    const DppRowRor8Op operation = dpp_row_ror8_op(in);
    if (!recognize.compute_dpp_row_ror8(in)) return reject_cfg(b, in.pc, "dpp-row-ror8-contract");
    const auto event = services.compute_dpp_ror8_event_for_pc.find(in.pc);
    if (event == services.compute_dpp_ror8_event_for_pc.end())
        return reject_cfg(b, in.pc, "dpp-row-ror8-event");
    const int dst = in.dst.value;
    const auto old = state.vreg.find(dst);
    const auto src0 = state.vreg.find(in.src[0].value);
    const uint32_t old_value = old == state.vreg.end() ? e.zero : old->second;
    uint32_t src0_value = src0 == state.vreg.end() ? e.zero : src0->second;
    uint32_t src1_value = e.zero;
    if (in.n_src > 1) {
        const auto src1 = state.vreg.find(in.src[1].value);
        src1_value = src1 == state.vreg.end() ? e.zero : src1->second;
    }
    if (operation == DppRowRor8Op::AddF32) {
        bool source_ok = true;
        src0_value = operand_bits(b, state, in, in.src[0], &source_ok);
        src1_value = operand_bits(b, state, in, in.src[1], &source_ok);
        if (!source_ok) return reject_cfg(b, in.pc, "dpp-row-fadd-source-unresolved");
    }
    if (b.native_subgroup_size) {
        // One exact native subgroup is one guest wave and this case is subgroup-uniform.
        // Every stride stays inside its 16-lane row. Encoded BC1/FI0 supplies zero when
        // the permuted source's EXEC bit is inactive; destination EXEC is independent.
        uint32_t valid_source = 0;
        const uint32_t rotated = b.subgroup_row_xor(
            src0_value, state.exec,
            [&] {
                uint32_t st = 0;
                dpp_row_xor_ctrl(in.dpp_ctrl, &st);
                return st;
            }(),
            &valid_source);
        const uint32_t bounded = b.sel(valid_source, rotated, e.zero);
        uint32_t result = bounded;
        if (operation == DppRowRor8Op::MinF32)
            result = b.fext2(Glsl_NMin, bounded, src1_value);
        else if (operation == DppRowRor8Op::MaxF32)
            result = b.fext2(Glsl_NMax, bounded, src1_value);
        else if (operation == DppRowRor8Op::AddF32)
            result = b.fbin(Op_FAdd, bounded, src1_value);
        state.vreg[dst] = b.sel(state.exec, result, old_value);
        end_lane_slots(e, state, dst);
    } else {
        b.store_function(pending_var, e.yes);
        b.store_function(active_var, state.exec);
        b.store_function(src0_var, src0_value);
        b.store_function(src1_var, src1_value);
        b.store_function(op_var, b.uconst(static_cast<uint32_t>(operation)));
        b.store_function(dst_var, b.uconst(static_cast<uint32_t>(dst)));
        b.store_function(event_var, b.uconst(event->second));
    }
    return true;
}

// ROW_ROR has its own event-isolated phase before another service reuses these planes.
bool DppRowRor8Service::emit_phase(DispatchEmission& e) const {
    if (!present) return true;
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& scratch = e.plan.scratch;
    if (!emit_portable_compute_dpp_row_ror8_phase(
            b, {pending_var, active_var, src0_var, src1_var, op_var, dst_var, event_var},
            scratch.dpp_value_base, scratch.dpp_metadata_base, services.compute_dpp_row_ror8_dsts,
            e.vars.vgprs, e.vars.lane_words, e.vars.lane_masks, services.has_compute_dpp_row_fadd))
        return reject_cfg(b, 0, "missing-dpp-row-ror8-dst");
    return true;
}

bool emit_dpp_add_row_mask(DispatchEmission& e, RegState& state, const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& recognize = e.recognize;
    if (!recognize.compute_dpp_add_row_mask(in))
        return reject_cfg(b, in.pc, "dpp-add-row-mask-contract");
    const int dst = in.dst.value;
    const auto old = state.vreg.find(dst);
    const auto addend = state.vreg.find(in.src[1].value);
    const uint32_t old_value = old == state.vreg.end() ? e.zero : old->second;
    const uint32_t addend_value = addend == state.vreg.end() ? e.zero : addend->second;
    const uint32_t lane = b.ibin(Op_BitwiseAnd, b.guest_lane_id(), b.uconst(b.wave_size - 1u));
    const uint32_t row = b.ibin(Op_ShiftRightLogical, lane, b.uconst(4));
    const uint32_t row_bit = b.ibin(Op_ShiftLeftLogical, b.uconst(1), row);
    const uint32_t row_selected =
        b.ucmp(Op_INotEqual, b.ibin(Op_BitwiseAnd, row_bit, b.uconst(in.dpp_row_mask)), e.zero);
    const uint32_t result = b.ibin(Op_IAdd, old_value, addend_value);
    state.vreg[dst] = b.sel(b.land(state.exec, row_selected), result, old_value);
    end_lane_slots(e, state, dst);
    return true;
}

}   // namespace prosper::gpu::dispatcher
