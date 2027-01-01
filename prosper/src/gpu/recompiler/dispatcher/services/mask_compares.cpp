// mask_compares.cpp -- SCC or VCC from comparing a whole wave mask.
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/ir/lower/wave_mask_compare.hpp"
#include "gpu/recompiler/ir/lower/vopc_mask_write.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"

namespace prosper::gpu::dispatcher {

bool mask_zero_compare_is_proven(const DispatchEmission& e, const Rdna2Inst& in) {
    // Wave32 has its own one-word MUST-domain filtering in load_state. Wave64 needs the
    // plan's pair-width analysis because a persisted Bool value is not itself a lifetime tag.
    return e.b.wave_size != 64 || e.plan.validity.at_pc.mask_zero_compare.contains(in.pc);
}

uint32_t mask_zero_compare_value(const SpirvCompute& b, const RegState& state, int source) {
    // The current GTA V sites name canonical VCC_LO as the low word of a B64 source. Its exact
    // per-lane value is stored separately from ordinary saved SGPR masks.
    if (b.wave_size == 64 && source == 106) return state.vcc;
    const auto found = state.sreg_bool.find(source);
    return found == state.sreg_bool.end() ? 0 : found->second;
}

bool emit_mask_zero_compare(DispatchEmission& e, const WaveVoteService& votes, RegState& state,
                            const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& recognize = e.recognize;
    if (b.is_vertex) {
        log_recompile_diagnostic(b.diagnostic, "graphics-cfg-reject", "terminal",
                                 "pc=%u reason=wave-mask-compare", in.pc);
        return false;
    }
    const int source = recognize.mask_zero_compare_candidate_source(in);
    const uint32_t value = mask_zero_compare_value(b, state, source);
    if (!mask_zero_compare_is_proven(e, in) || !value)
        return reject_cfg(b, in.pc, "missing-mask-compare-source");
    if (b.native_subgroup_size || b.is_fragment) {
        const uint32_t wave_any =
            b.is_fragment ? b.fragment_wave_any(value) : b.native_wave_any(value);
        if (!wave_any) return reject_cfg(b, in.pc, "mask-vote");
        state.scc = recognize.mask_zero_compare_inverts(in) ? b.logical_not(wave_any) : wave_any;
    } else {
        votes.publish_scc(e, value, recognize.mask_zero_compare_inverts(in));
    }
    return true;
}

bool emit_exec_saved_mask_compare(DispatchEmission& e, const WaveVoteService& votes,
                                  RegState& state, const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& recognize = e.recognize;
    const int source = recognize.exec_saved_mask_compare_source(in);
    const auto saved_mask = state.sreg_bool.find(source);
    if (saved_mask == state.sreg_bool.end())
        return reject_cfg(b, in.pc, "missing-exec-saved-mask-compare-source");
    const uint32_t mismatch =
        b.bsel(state.exec, b.logical_not(saved_mask->second), saved_mask->second);
    if (b.native_subgroup_size) {
        const uint32_t different = b.native_wave_any(mismatch);
        if (!different) return reject_cfg(b, in.pc, "exec-saved-mask-vote");
        state.scc = in.opcode == 0x12 ? b.logical_not(different) : different;
    } else {
        votes.publish_scc(e, mismatch, in.opcode == 0x12);
    }
    return true;
}

bool emit_vopc_mask_zero_compare(DispatchEmission& e, const WaveVoteService& votes, RegState& state,
                                 const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& recognize = e.recognize;
    if (b.is_vertex) {
        log_recompile_diagnostic(b.diagnostic, "graphics-cfg-reject", "terminal",
                                 "pc=%u reason=vopc-wave-mask-compare", in.pc);
        return false;
    }
    const auto publish = [&](uint32_t condition) {
        const int to = in.dst.value;
        const uint32_t lanes = b.land(state.exec, condition);
        if (to == 106) {
            state.vcc = lanes;
            state.sreg_bool[106] = lanes;
            state.sreg_bool_narrowed[106] = true;
        } else {
            ir::write_vopc_mask(b, state, in, condition, false);
        }
        if (const auto saved = e.vars.masks.find(to); saved != e.vars.masks.end())
            b.store_function(saved->second, lanes);
        return true;
    };
    if (recognize.vopc_compares_two_masks(in)) {
        const uint32_t different = ir::wave_masks_differ(b, state, in);
        if (!different) return reject_cfg(b, in.pc, "missing-vopc-mask-compare-source");
        return publish(in.opcode == 0xe2 ? b.logical_not(different) : different);
    }
    const int source = recognize.vopc_mask_zero_compare_source(in);
    const auto saved_value = state.sreg_bool.find(source);
    const uint32_t mask = source == 106 && state.vcc             ? state.vcc
                          : saved_value != state.sreg_bool.end() ? saved_value->second
                                                                 : 0;
    if (!mask) return reject_cfg(b, in.pc, "missing-vopc-mask-compare-source");
    const uint32_t value = vopc_mask_zero_compare_lanes(b, state, in, mask);
    if (b.native_subgroup_size || b.is_fragment) {
        const uint32_t wave_any =
            b.is_fragment ? b.fragment_wave_any(value) : b.native_wave_any(value);
        if (!wave_any) return reject_cfg(b, in.pc, "vopc-mask-vote");
        return publish(recognize.vopc_mask_zero_compare_inverts(in) ? b.logical_not(wave_any)
                                                                    : wave_any);
    }
    votes.publish_vcc(e, value, recognize.vopc_mask_zero_compare_inverts(in));
    return true;
}

bool emit_b64_mask_scc_vote(DispatchEmission& e, const WaveVoteService& votes, RegState& state,
                            const Rdna2Inst& in) {
    auto& b = e.b;
    const uint32_t value = cfg_b64_mask_scc_value(in, state, b.is_fragment_packet());
    if (!value) return reject_cfg(b, in.pc, "missing-b64-mask-scc-source");
    if (b.native_subgroup_size || b.is_fragment) {
        const uint32_t wave_any =
            b.is_fragment ? b.fragment_wave_any(value) : b.native_wave_any(value);
        if (!wave_any) return reject_cfg(b, in.pc, "b64-mask-scc-vote");
        state.scc = wave_any;
    } else {
        votes.publish_scc(e, value, false);
    }
    return true;
}

void SavedMaskPairService::declare(DispatchEmission& e) {
    present = !e.plan.saved_mask_pairs.events.empty();
    if (!present) return;
    pending_var = e.bool_var();
    event_var = e.word_var();
}

void SavedMaskPairService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(event_var, e.zero);
}

void SavedMaskPairService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(event_var, e.zero);
}

bool SavedMaskPairService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in,
                                   const WaveVoteService& votes) const {
    auto& b = e.b;
    const auto& recognize = e.recognize;
    if (b.is_fragment) {
        const auto event = e.plan.saved_mask_pairs.event_for_pc.find(in.pc);
        if (event == e.plan.saved_mask_pairs.event_for_pc.end())
            return reject_cfg(b, in.pc, "saved-mask-pair-event");
        b.store_function(pending_var, e.yes);
        b.store_function(event_var, b.uconst(event->second));
    } else {
        const auto sources = recognize.saved_mask_pair_compare_sources(in);
        const uint32_t first = saved_pair_mask(state, sources[0]);
        const uint32_t second = saved_pair_mask(state, sources[1]);
        if (!first || !second)
            return reject_cfg(b, in.pc, "missing-saved-mask-pair-compare-source");
        const uint32_t mismatch = b.bsel(first, b.logical_not(second), second);
        if (b.native_subgroup_size) {
            const uint32_t different = b.native_wave_any(mismatch);
            if (!different) return reject_cfg(b, in.pc, "saved-mask-pair-vote");
            state.scc = in.opcode == 0x12 ? b.logical_not(different) : different;
        } else {
            votes.publish_scc(e, mismatch, in.opcode == 0x12);
        }
    }
    return true;
}

// Fragment saved-mask pair comparisons execute their subgroup votes here, outside the
// lane-divergent dispatcher switch.  Every invocation evaluates every static event from the
// persistent mask register file, so a mismatch bit remains visible even when that lane is
// currently parked at another guest PC.  The publishing lane's event tag selects the exact
// operand pair and EQ/LG polarity whose result updates its SCC.
bool SavedMaskPairService::emit_phase(DispatchEmission& e) const {
    auto& b = e.b;
    if (!present) return true;
    const uint32_t pending = b.load_function(b.t_bool, pending_var);
    const uint32_t event = b.load_function(b.t_u32, event_var);
    for (size_t index = 0; index < e.plan.saved_mask_pairs.events.size(); ++index) {
        const auto& compare = e.plan.saved_mask_pairs.events[index];
        const auto first_var = e.vars.masks.find(compare.first);
        const auto second_var = e.vars.masks.find(compare.second);
        if (first_var == e.vars.masks.end() || second_var == e.vars.masks.end())
            return reject_cfg(b, 0, "missing-saved-mask-pair-common-source");
        const uint32_t first = b.load_function(b.t_bool, first_var->second);
        const uint32_t second = b.load_function(b.t_bool, second_var->second);
        const uint32_t mismatch = b.bsel(first, b.logical_not(second), second);
        const uint32_t different = b.fragment_wave_any(mismatch);
        if (!different) return reject_cfg(b, 0, "saved-mask-pair-common-vote");
        const uint32_t result = compare.opcode == 0x12 ? b.logical_not(different) : different;
        const uint32_t selected =
            b.land(pending, b.ucmp(Op_IEqual, event, b.uconst(static_cast<uint32_t>(index + 1))));
        const uint32_t old = b.load_function(b.t_bool, e.vars.scc);
        b.store_function(e.vars.scc, b.bsel(selected, result, old));
    }
    return true;
}

}   // namespace prosper::gpu::dispatcher
