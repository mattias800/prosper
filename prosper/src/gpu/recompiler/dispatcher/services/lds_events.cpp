// lds_events.cpp -- LDS stores and float atomics that must not overlap another event.
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"

#include <utility>
#include <vector>

namespace prosper::gpu::dispatcher {

void LdsStoreService::declare(DispatchEmission& e) {
    present = !e.plan.services.synchronized_lds_store_pcs.empty();
    if (!present) return;
    pending_var = e.bool_var();
    active_var = e.bool_var();
    count_var = e.word_var();
    for (uint32_t& var : idx_vars) var = e.word_var();
    for (uint32_t& var : value_vars) var = e.word_var();
}

void LdsStoreService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(count_var, e.zero);
    for (uint32_t var : idx_vars) e.b.store_function(var, e.zero);
    for (uint32_t var : value_vars) e.b.store_function(var, e.zero);
}

void LdsStoreService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(active_var, e.no);
    e.b.store_function(count_var, e.zero);
}

bool LdsStoreService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    if (!services.synchronized_lds_store_pcs.contains(in.pc) || in.fmt != Rdna2Format::DS ||
        in.ds_gds)
        return reject_cfg(b, in.pc, "lds-store-common-phase-contract");
    b.declare_lds();
    if (!b.lds_var) return reject_cfg(b, in.pc, "lds-store-common-phase-lds");
    auto vread = [&](int reg) { return vgpr_or_zero(e, state, in, reg); };
    std::vector<std::pair<uint32_t, uint32_t>> writes;
    auto append_write = [&](uint32_t idx, int value_reg) {
        writes.emplace_back(idx, vread(value_reg));
    };
    if (in.opcode == 0xb0) {
        const auto m0 = state.sreg.find(124);
        if (m0 == state.sreg.end()) return reject_cfg(b, in.pc, "lds-store-common-phase-m0");
        const uint32_t base = b.ibin(Op_BitwiseAnd, m0->second, b.uconst(0xffffu));
        const uint32_t tid = b.ibin(Op_BitwiseAnd, b.linear_localid, b.uconst(b.wave_size - 1u));
        const uint32_t byte_address = b.ibin(Op_IAdd, b.ibin(Op_IAdd, base, b.uconst(in.literal)),
                                             b.ibin(Op_ShiftLeftLogical, tid, b.uconst(2)));
        append_write(b.ibin(Op_ShiftRightLogical, byte_address, b.uconst(2)), in.src[1].value);
    } else if (in.opcode == 0x0e || in.opcode == 0x0f || in.opcode == 0x4e || in.opcode == 0x4f) {
        // Two addresses; the st64 forms (0x0f, 0x4f) count their offsets in 64 elements.
        const uint32_t base = b.ibin(Op_ShiftRightLogical, vread(in.src[0].value), b.uconst(2));
        const uint32_t width = in.opcode >= 0x4e ? 2u : 1u;
        const uint32_t stride = in.opcode == 0x0f || in.opcode == 0x4f ? width * 64u : width;
        const uint32_t offset0 = (in.literal & 0xffu) * stride;
        const uint32_t offset1 = ((in.literal >> 8u) & 0xffu) * stride;
        const uint32_t idx0 = offset0 ? b.ibin(Op_IAdd, base, b.uconst(offset0)) : base;
        const uint32_t idx1 = offset1 ? b.ibin(Op_IAdd, base, b.uconst(offset1)) : base;
        for (uint32_t word = 0; word < width; ++word)
            append_write(word ? b.ibin(Op_IAdd, idx0, b.uconst(word)) : idx0,
                         in.src[1].value + static_cast<int>(word));
        if ((in.literal & 0xffu) != ((in.literal >> 8u) & 0xffu))
            for (uint32_t word = 0; word < width; ++word)
                append_write(word ? b.ibin(Op_IAdd, idx1, b.uconst(word)) : idx1,
                             in.src[2].value + static_cast<int>(word));
    } else if (in.opcode == 0x0d || in.opcode == 0x4d || in.opcode == 0xde || in.opcode == 0xdf) {
        const uint32_t byte_address = b.ibin(Op_IAdd, vread(in.src[0].value), b.uconst(in.literal));
        const uint32_t base = b.ibin(Op_ShiftRightLogical, byte_address, b.uconst(2));
        const uint32_t width = in.opcode == 0x0d   ? 1u
                               : in.opcode == 0x4d ? 2u
                               : in.opcode == 0xde ? 3u
                                                   : 4u;
        for (uint32_t word = 0; word < width; ++word)
            append_write(word ? b.ibin(Op_IAdd, base, b.uconst(word)) : base,
                         in.src[1].value + static_cast<int>(word));
    }
    if (writes.empty() || writes.size() > idx_vars.size())
        return reject_cfg(b, in.pc, "lds-store-common-phase-shape");
    b.store_function(pending_var, e.yes);
    b.store_function(active_var, state.exec);
    b.store_function(count_var, b.uconst(static_cast<uint32_t>(writes.size())));
    for (size_t word = 0; word < writes.size(); ++word) {
        b.store_function(idx_vars[word], writes[word].first);
        b.store_function(value_vars[word], writes[word].second);
    }
    return true;
}

// Atomicized LDS-store common phase. Each guest DS_WRITE packet is one dispatcher event. The
// trailing barrier completes every lane's complete packet before another guest store packet can
// begin, preserving RDNA wave instruction order even when two packets' address footprints alias.
void LdsStoreService::emit_phase(DispatchEmission& e) const {
    auto& b = e.b;
    if (!present) return;
    b.barrier();
    const uint32_t pending_and_active =
        b.land(b.load_function(b.t_bool, pending_var), b.load_function(b.t_bool, active_var));
    const uint32_t count = b.load_function(b.t_u32, count_var);
    for (uint32_t word = 0; word < idx_vars.size(); ++word) {
        const uint32_t word_block = b.id(), word_merge = b.id();
        const uint32_t perform_word =
            b.land(pending_and_active, b.ucmp(Op_UGreaterThan, count, b.uconst(word)));
        b.emit_selmerge(word_merge);
        b.emit_condbranch(perform_word, word_block, word_merge);
        b.emit_label(word_block);
        b.lds_atomic(Op_AtomicExchange, b.load_function(b.t_u32, idx_vars[word]),
                     b.load_function(b.t_u32, value_vars[word]), false, e.yes);
        b.emit_branch(word_merge);
        b.emit_label(word_merge);
        // Wide/write2 DS instructions have ordered component effects. Keep each component's
        // exchange globally complete before the following one can begin; the barrier remains
        // outside the conditional so every workgroup invocation participates.
        b.barrier();
    }
}

void LdsFMinMaxService::declare(DispatchEmission& e) {
    present = !e.plan.services.lds_fminmax_pcs.empty();
    if (!present) return;
    pending_var = e.bool_var();
    active_var = e.bool_var();
    min_var = e.bool_var();
    idx_var = e.word_var();
    value_var = e.word_var();
}

void LdsFMinMaxService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(min_var, e.no);
    e.b.store_function(idx_var, e.zero);
    e.b.store_function(value_var, e.zero);
}

void LdsFMinMaxService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(active_var, e.no);
}

bool LdsFMinMaxService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    if (!services.lds_fminmax_pcs.contains(in.pc) || in.ds_gds ||
        (in.words[1] & 0xffff0000u) != 0u ||
        (in.opcode != kDsOpcodeMinF32 && in.opcode != kDsOpcodeMaxF32))
        return reject_cfg(b, in.pc, "lds-fminmax-common-phase-contract");
    b.declare_lds();
    if (!b.lds_var) return reject_cfg(b, in.pc, "lds-fminmax-lds");
    const uint32_t byte_address =
        b.ibin(Op_IAdd, vgpr_or_zero(e, state, in, in.src[0].value), b.uconst(in.literal));
    b.store_function(pending_var, e.yes);
    b.store_function(active_var, state.exec);
    b.store_function(min_var, in.opcode == kDsOpcodeMinF32 ? e.yes : e.no);
    b.store_function(idx_var, b.ibin(Op_ShiftRightLogical, byte_address, b.uconst(2)));
    b.store_function(value_var, vgpr_or_zero(e, state, in, in.src[1].value));
    return true;
}

// DS_MIN/MAX_F32 common phase. Dispatcher cases publish one lane-local atomic request without
// touching LDS. Every invocation, including lanes whose guest wave trapped or ended, reaches the
// publication barrier here. The trailing barrier completes this event before the next dispatcher
// iteration can execute another atomic or the lane-zero gather. Admission requires a single guest
// wave whenever ordinary initializer stores precede the atomics, so this does not invent ownership
// between independently executing guest waves.
void LdsFMinMaxService::emit_phase(DispatchEmission& e) const {
    auto& b = e.b;
    if (!present) return;
    b.barrier();
    const uint32_t perform =
        b.land(b.load_function(b.t_bool, pending_var), b.load_function(b.t_bool, active_var));
    const uint32_t atomic_block = b.id(), atomic_merge = b.id();
    b.emit_selmerge(atomic_merge);
    b.emit_condbranch(perform, atomic_block, atomic_merge);
    b.emit_label(atomic_block);
    const uint32_t min_block = b.id(), max_block = b.id(), operation_merge = b.id();
    const uint32_t is_min = b.load_function(b.t_bool, min_var);
    b.emit_selmerge(operation_merge);
    b.emit_condbranch(is_min, min_block, max_block);
    b.emit_label(min_block);
    b.lds_atomic_fminmax(b.load_function(b.t_u32, idx_var), b.load_function(b.t_u32, value_var),
                         true, false, e.yes);
    b.emit_branch(operation_merge);
    b.emit_label(max_block);
    b.lds_atomic_fminmax(b.load_function(b.t_u32, idx_var), b.load_function(b.t_u32, value_var),
                         false, false, e.yes);
    b.emit_branch(operation_merge);
    b.emit_label(operation_merge);
    b.emit_branch(atomic_merge);
    b.emit_label(atomic_merge);
    b.barrier();
}

}   // namespace prosper::gpu::dispatcher
