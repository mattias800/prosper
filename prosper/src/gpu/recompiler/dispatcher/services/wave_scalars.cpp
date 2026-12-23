// wave_scalars.cpp -- operations that make one wave-uniform scalar or mask out of all lanes.
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_cfg_readfirstlane.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"
#include "gpu/recompiler/rdna2_portable_mask_dispatch.hpp"
#include "gpu/recompiler/fragment_packet_definedness.hpp"

namespace prosper::gpu::dispatcher {

void PacketWqmService::declare(DispatchEmission& e) {
    present = !e.plan.services.packet_wqm_event_for_pc.empty();
    if (!present) return;
    pending_var = e.bool_var();
    source_var = e.bool_var();
    event_var = e.word_var();
    dst_var = e.word_var();
}

void PacketWqmService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(dst_var, e.zero);
}

void PacketWqmService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(source_var, e.no);
    e.b.store_function(event_var, e.zero);
}

bool PacketWqmService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in,
                               PacketRawMasks& raw_masks) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    // Snapshot before any destination invalidation, including EXEC/VCC and SGPR aliases.
    const auto& source = in.src[0];
    uint32_t bit = 0;
    if (source.kind == OperandKind::Special && source.value == 126)
        bit = state.exec;
    else if (source.kind == OperandKind::Special && source.value == 106)
        bit = state.vcc;
    else if (source.kind == OperandKind::InlineInt && (source.value == 0 || source.value == -1))
        bit = source.value ? e.yes : e.no;
    else if (source.kind == OperandKind::SGPR) {
        const auto mask = state.sreg_bool.find(source.value);
        if (mask != state.sreg_bool.end() && !state.sreg_bool_b32.contains(source.value)) {
            bit = mask->second;
        } else {
            const auto low = state.sreg.find(source.value);
            const auto high = state.sreg.find(source.value + 1);
            if (low != state.sreg.end() && high != state.sreg.end()) {
                const uint32_t word = b.sel(b.ucmp(Op_ULessThan, b.linear_localid, b.uconst(32)),
                                            low->second, high->second);
                bit = b.ucmp(Op_INotEqual,
                             b.ibin(Op_BitwiseAnd,
                                    b.ibin(Op_ShiftRightLogical, word,
                                           b.ibin(Op_BitwiseAnd, b.linear_localid, b.uconst(31))),
                                    b.uconst(1)),
                             e.zero);
            }
        }
    }
    if (!bit) return reject_cfg(b, in.pc, "packet-wqm-source-state-unavailable");
    b.store_function(pending_var, e.yes);
    b.store_function(source_var, bit);
    b.store_function(event_var, b.uconst(services.packet_wqm_event_for_pc.at(in.pc)));
    const int dst = in.dst.value;
    b.store_function(dst_var, b.uconst(static_cast<uint32_t>(dst)));
    raw_masks.stage(b, state, in, true);
    for (int word : {dst, dst + 1}) {
        state.sreg.erase(word);
        state.sreg_input.erase(word);
        state.sreg_srt.erase(word);
    }
    for (int base : {dst - 1, dst, dst + 1}) {
        state.sreg_bool.erase(base);
        state.sreg_bool_narrowed.erase(base);
        state.sreg_bool_b32.erase(base);
        state.sreg_wave64_mask_half.erase(base);
        state.sreg_wave64_mask_half_index.erase(base);
    }
    // The common phase publishes the result after save_state, before successor dispatch.
    return true;
}

bool PacketWqmService::emit_phase(DispatchEmission& e) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& scratch = e.plan.scratch;
    if (!present) return true;
    // Only common-phase code may call this Workgroup service: every physical participant,
    // including EXEC-off/ended workers, reaches its publish/consume barriers.
    const uint32_t pending = b.load_function(b.t_bool, pending_var);
    const uint32_t source = b.load_function(b.t_bool, source_var);
    const uint32_t tag = b.load_function(b.t_u32, event_var);
    const auto [widened, any_result] =
        b.packet_wqm_b64(source, pending, tag, scratch.wave_result_base);
    if (!widened || !any_result) return reject_cfg(b, 0, "packet-wqm-ownership-contract");
    b.store_function(e.vars.scc,
                     b.bsel(pending, any_result, b.load_function(b.t_bool, e.vars.scc)));
    const uint32_t dst = b.load_function(b.t_u32, dst_var);
    for (int reg : services.packet_wqm_dsts) {
        const uint32_t selected =
            b.land(pending, b.ucmp(Op_IEqual, dst, b.uconst(static_cast<uint32_t>(reg))));
        const uint32_t destination = reg == 126                   ? e.vars.exec
                                     : reg == 106                 ? e.vars.vcc
                                     : e.vars.masks.contains(reg) ? e.vars.masks.at(reg)
                                                                  : 0;
        if (!destination) return reject_cfg(b, 0, "packet-wqm-destination-state-unavailable");
        b.store_function(destination,
                         b.bsel(selected, widened, b.load_function(b.t_bool, destination)));
    }
    return true;
}

void MaskReductionService::declare(DispatchEmission& e) {
    present = !e.plan.services.portable_mask_reduction_event_for_pc.empty();
    if (!present) return;
    pending_var = e.bool_var();
    mask_var = e.bool_var();
    event_var = e.word_var();
    count_var = e.bool_var();
    if (std::ranges::any_of(e.request.ins, [&](const Rdna2Inst& in) {
            return in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeFlbitI32B64 &&
                   e.recognize.portable_mask_reduction_candidate(in);
        }))
        leading_var = e.bool_var();
    dst_var = e.word_var();
}

void MaskReductionService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(count_var, e.no);
    if (leading_var) e.b.store_function(leading_var, e.no);
    e.b.store_function(dst_var, e.zero);
}

void MaskReductionService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(mask_var, e.no);
    e.b.store_function(event_var, e.zero);
}

bool MaskReductionService::publish(DispatchEmission& e, RegState& state,
                                   const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& recognize = e.recognize;
    const int source = recognize.wave64_mask_reduction_source(in);
    const auto saved = state.sreg_bool.find(source);
    const uint32_t mask = source == 126                    ? state.exec
                          : source == 106                  ? state.vcc
                          : saved != state.sreg_bool.end() ? saved->second
                                                           : 0;
    if (!mask) return reject_cfg(b, in.pc, "mask-reduction-source");
    b.store_function(pending_var, e.yes);
    b.store_function(mask_var, mask);
    b.store_function(event_var, b.uconst(services.portable_mask_reduction_event_for_pc.at(in.pc)));
    b.store_function(count_var, in.opcode == kSop1OpcodeBcnt1I32B64 ? e.yes : e.no);
    if (leading_var)
        b.store_function(leading_var, in.opcode == kSop1OpcodeFlbitI32B64 ? e.yes : e.no);
    b.store_function(dst_var, b.uconst(static_cast<uint32_t>(in.dst.value)));
    // The common phase supplies scalar DATA after save_state. End every overlapping
    // mask lifetime now, just as the ordinary scalar lowering does.
    const int dst = in.dst.value;
    state.sreg.erase(dst);
    state.sreg_input.erase(dst);
    state.sreg_srt.erase(dst);
    for (int base : {dst, dst - 1}) {
        state.sreg_bool.erase(base);
        state.sreg_bool_narrowed.erase(base);
        state.sreg_bool_b32.erase(base);
        state.sreg_wave64_mask_half.erase(base);
    }
    if (dst == 106 || dst == 107) state.vcc = 0;
    return true;
}

bool MaskReductionService::emit_phase(DispatchEmission& e, const WavePosition& at) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& scratch = e.plan.scratch;
    if (!present) return true;
    // Scalar mask operations ignore EXEC for their destination write. All launched guest
    // lanes publish the physical source bit, including EXEC-off lanes. The static event tag
    // and the guest-wave slice prevent unrelated sites/waves from supplying mask bits.
    // A padded ACTIVE prefix was excluded at admission: it cannot supply absent mask bits.
    const uint32_t pending = b.load_function(b.t_bool, pending_var);
    const uint32_t mask = b.load_function(b.t_bool, mask_var);
    const uint32_t tag = b.load_function(b.t_u32, event_var);
    const uint32_t encoded =
        b.sel(pending,
              b.ibin(Op_BitwiseOr, b.ibin(Op_ShiftLeftLogical, tag, b.uconst(1)),
                     b.sel(mask, b.uconst(1), e.zero)),
              e.zero);
    b.cfg_scratch_store(b.linear_localid, encoded);
    b.barrier();
    const uint32_t leader = b.id(), assembled = b.id();
    const uint32_t is_leader = b.land(pending, b.ucmp(Op_IEqual, at.lane, e.zero));
    b.emit_selmerge(assembled);
    b.emit_condbranch(is_leader, leader, assembled);
    b.emit_label(leader);
    const uint32_t base = b.ibin(Op_ShiftLeftLogical, at.wave, b.uconst(6));
    uint32_t count = e.zero, first = b.uconst(UINT32_MAX), leading = first;
    for (uint32_t lane = 0; lane < 64; ++lane) {
        const uint32_t index = b.ibin(Op_IAdd, base, b.uconst(lane));
        const uint32_t valid = b.ucmp(Op_ULessThan, index, b.uconst(b.local_count));
        const uint32_t value = b.cfg_scratch_load(b.sel(valid, index, e.zero));
        const uint32_t include = b.land(
            valid, b.land(b.ucmp(Op_IEqual, b.ibin(Op_ShiftRightLogical, value, b.uconst(1)), tag),
                          b.ucmp(Op_INotEqual, b.ibin(Op_BitwiseAnd, value, b.uconst(1)), e.zero)));
        count = b.ibin(Op_IAdd, count, b.sel(include, b.uconst(1), e.zero));
        first = b.sel(b.land(include, b.ucmp(Op_IEqual, first, b.uconst(UINT32_MAX))),
                      b.uconst(lane), first);
        if (leading_var) leading = b.sel(include, b.uconst(63 - lane), leading);
    }
    if (leading_var) first = b.sel(b.load_function(b.t_bool, leading_var), leading, first);
    const uint32_t is_count = b.load_function(b.t_bool, count_var);
    b.cfg_scratch_store(b.ibin(Op_IAdd, b.uconst(scratch.wave_result_base), at.wave),
                        b.sel(is_count, count, first));
    b.emit_branch(assembled);
    b.emit_label(assembled);
    b.barrier();
    const uint32_t result =
        b.cfg_scratch_load(b.ibin(Op_IAdd, b.uconst(scratch.wave_result_base), at.wave));
    const uint32_t dst = b.load_function(b.t_u32, dst_var);
    if (!store_scalar_wave_result(e, pending, dst, result, services.portable_mask_reduction_dsts,
                                  "missing-mask-reduction-dst"))
        return false;
    // RDNA2 ISA 70648 section 12.3: BCNT sets SCC=(count != 0); FF1 and FLBIT preserve it.
    const uint32_t writes_scc = b.land(pending, b.load_function(b.t_bool, count_var));
    b.store_function(e.vars.scc, b.bsel(writes_scc, b.ucmp(Op_INotEqual, result, e.zero),
                                        b.load_function(b.t_bool, e.vars.scc)));
    b.barrier();
    return true;
}

void MaskFfbhService::declare(DispatchEmission& e) {
    present = !e.plan.services.portable_mask_ffbh_event_for_pc.empty();
    if (!present) return;
    pending_var = e.bool_var();
    mask_var = e.bool_var();
    write_var = e.bool_var();
    event_var = e.word_var();
    half_var = e.word_var();
    dst_var = e.word_var();
}

void MaskFfbhService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(event_var, e.zero);
    e.b.store_function(half_var, e.zero);
    e.b.store_function(dst_var, e.zero);
}

void MaskFfbhService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(mask_var, e.no);
    e.b.store_function(write_var, e.no);
    e.b.store_function(event_var, e.zero);
}

bool MaskFfbhService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto [mask, half] = portable_mask_common_ffbh_source(b, state, in);
    const auto event = services.portable_mask_ffbh_event_for_pc.find(in.pc);
    if (!mask || event == services.portable_mask_ffbh_event_for_pc.end())
        return reject_cfg(b, in.pc, "mask-ffbh-source");
    b.store_function(pending_var, e.yes);
    b.store_function(mask_var, mask);
    b.store_function(write_var, state.exec);
    b.store_function(event_var, b.uconst(event->second));
    b.store_function(half_var, b.uconst(half));
    b.store_function(dst_var, b.uconst(static_cast<uint32_t>(in.dst.value)));
    return true;
}

bool MaskFfbhService::emit_phase(DispatchEmission& e, const WavePosition& at) const {
    if (!present) return true;
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& scratch = e.plan.scratch;
    if (!emit_cfg_mask_ffbh_phase(b, pending_var, mask_var, write_var, event_var, half_var, dst_var,
                                  at.lane, at.wave, scratch.wave_result_base,
                                  services.portable_mask_ffbh_dsts, e.vars.vgprs, e.vars.lane_words,
                                  e.vars.lane_masks))
        return reject_cfg(b, 0, "missing-mask-ffbh-dst");
    return true;
}

void ReadfirstlaneService::declare(DispatchEmission& e) {
    present = !e.plan.services.portable_readfirstlane_event_for_pc.empty();
    if (!present) return;
    pending_var = e.bool_var();
    exec_var = e.bool_var();
    source_var = e.word_var();
    event_var = e.word_var();
    dst_var = e.word_var();
}

void ReadfirstlaneService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(source_var, e.zero);
    e.b.store_function(dst_var, e.zero);
}

void ReadfirstlaneService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(exec_var, e.no);
    e.b.store_function(event_var, e.zero);
}

bool ReadfirstlaneService::publish(DispatchEmission& e, RegState& state,
                                   const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    bool source_ok = true;
    if (refuse_arbitrary_placeholder_operand(b, state, in, in.src[0], &source_ok)) return false;
    const auto source = state.vreg.find(in.src[0].value);
    if (source == state.vreg.end() || state.vgpr_lane_slots.contains(in.src[0].value) ||
        state.vgpr_lane_mask_slots.contains(in.src[0].value))
        return reject_cfg(b, in.pc, "portable-readfirstlane-source");
    note_readfirst(b, in, true);
    b.store_function(pending_var, e.yes);
    b.store_function(exec_var, state.exec);
    b.store_function(source_var, vgpr_or_zero(e, state, in, in.src[0].value));
    b.store_function(event_var, b.uconst(services.portable_readfirstlane_event_for_pc.at(in.pc)));
    b.store_function(dst_var, b.uconst(static_cast<uint32_t>(in.dst.value)));
    state.sreg.erase(in.dst.value);
    state.sreg_input.erase(in.dst.value);
    state.sreg_srt.erase(in.dst.value);
    for (int base : {in.dst.value, in.dst.value - 1}) {
        if (base != in.dst.value && state.sreg_bool_b32.contains(base)) continue;
        state.sreg_bool.erase(base);
        state.sreg_bool_narrowed.erase(base);
        state.sreg_bool_b32.erase(base);
        state.sreg_wave64_mask_half.erase(base);
    }
    if (in.dst.value == 106 || (in.dst.value == 107 && b.wave_size == 64)) state.vcc = 0;
    return true;
}

bool ReadfirstlaneService::emit_phase(DispatchEmission& e, const WavePosition& at) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& shape = e.plan.shape;
    const auto& scratch = e.plan.scratch;
    const uint32_t initial_active = e.request.initial_active;
    if (!present) return true;
    const auto [pending, dst, result] = emit_cfg_readfirstlane_gather(
        b, {initial_active, shape.padded_lanes, at.lane, at.wave, scratch.wave_result_base, e.zero,
            pending_var, event_var, exec_var, source_var, dst_var});
    if (!store_scalar_wave_result(e, pending, dst, result, services.portable_readfirstlane_dsts,
                                  "missing-readfirstlane-dst"))
        return false;
    // SCC is unchanged. The new scalar is wave-uniform, not workgroup-uniform.
    b.barrier();
    return true;
}

void ReadlaneService::declare(DispatchEmission& e) {
    present = !e.plan.services.portable_readlane_event_for_pc.empty();
    if (!present) return;
    pending_var = e.bool_var();
    source_var = e.word_var();
    selector_var = e.word_var();
    dst_var = e.word_var();
}

void ReadlaneService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(source_var, e.zero);
    e.b.store_function(selector_var, e.zero);
    e.b.store_function(dst_var, e.zero);
}

void ReadlaneService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
}

bool ReadlaneService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    if (!services.portable_readlane_event_for_pc.contains(in.pc))
        return reject_cfg(b, in.pc, "portable-readlane-event");
    const auto source = state.vreg.find(in.src[0].value);
    if (source == state.vreg.end()) return reject_cfg(b, in.pc, "portable-readlane-source");
    bool selector_ok = true;
    const uint32_t selector = operand_bits(b, state, in, in.src[1], &selector_ok);
    if (!selector_ok || !selector) return reject_cfg(b, in.pc, "portable-readlane-selector");
    b.store_function(pending_var, e.yes);
    b.store_function(source_var, vgpr_or_zero(e, state, in, in.src[0].value));
    b.store_function(selector_var, selector);
    b.store_function(dst_var, b.uconst(static_cast<uint32_t>(in.dst.value)));
    state.sreg.erase(in.dst.value);
    state.sreg_input.erase(in.dst.value);
    state.sreg_srt.erase(in.dst.value);
    return true;
}

bool ReadlaneService::emit_phase(DispatchEmission& e) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    auto* packet_definedness = e.request.packet_definedness;
    if (!present) return true;
    if (!emit_cfg_readlane_phase(b, packet_definedness, pending_var, source_var, selector_var,
                                 dst_var, services.portable_readlane_dsts, e.vars.sgprs,
                                 e.vars.masks, e.vars.mask_halves, e.vars.vcc))
        return reject_cfg(b, 0, "missing-portable-readlane-dst");
    return true;
}

}   // namespace prosper::gpu::dispatcher
