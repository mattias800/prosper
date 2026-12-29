// case_body.cpp -- emits one guest block, up to its terminator or the service that ends it.
#include "gpu/recompiler/dispatcher/dispatch_case.hpp"
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_active_vector_words.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/fragment_packet_definedness.hpp"
#include "gpu/recompiler/rdna2_dpp_quad_or.hpp"
#include "gpu/recompiler/rdna2_dpp_row_ror8.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"
#include "gpu/recompiler/rdna2_guest_word_validity.hpp"
#include "gpu/recompiler/rdna2_portable_mask_dispatch.hpp"
#include "gpu/recompiler/rdna2_reject_words.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"
#include "gpu/recompiler/rdna2_scalar_exec_scopes.hpp"
#include "gpu/recompiler/rdna2_spill_slot_domain.hpp"
#include "gpu/recompiler/rdna2_unresolved_operand.hpp"
#include "gpu/recompiler/rdna2_wave32_dispatch_words.hpp"

#include <cstdio>

namespace prosper::gpu::dispatcher {
namespace {

// The scalar V_READFIRSTLANE_B32 just wrote is the wave's in every lane that reads it: broadcast, or
// this lane's own where that is shown to come to the same (ReadfirstRoute::EqualLanes).
bool holds_first_lanes_value(const SpirvCompute& b, const RegState& state, const Rdna2Inst& in) {
    const auto value = state.sreg.find(in.dst.value);
    if (value == state.sreg.end()) return false;
    if (!state.lane_local_scalars.contains(value->second)) return true;
    const auto own = b.own_lane_readfirst.find(in.pc);
    return own != b.own_lane_readfirst.end() && own->second == ReadfirstRoute::EqualLanes;
}

ServiceKind select_lane_service(const DispatchEmission& e, const CrossLaneServices& cross_lane,
                                const RegState& state, const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const bool takes_word =
        b.is_fragment_packet() ||
        (mask_gives_words(b) && !e.plan.validity.at_pc.mbcnt_mask_root.contains(in.pc));
    if (in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x365 || in.opcode == 0x366) &&
        !mbcnt_has_intrinsic_numeric_source(in) &&
        !e.plan.validity.at_pc.mbcnt_word.contains(in.pc) &&
        !(takes_word && mbcnt_has_scalar_numeric_source(state, in.src[0]))) {
        // Packet load_state MUST-filters scalar words before this decision. A
        // definite DATA word belongs to emit_alu's numeric prefix, not a peer
        // population. The unresolved sibling of an overwritten mask still refuses.
        // With masks kept as words the same holds of one half that outlived the other.
        return ServiceKind::Mbcnt;
    }
    if (in.fmt == Rdna2Format::DS && (in.opcode == 0x3d || in.opcode == 0x3e))
        return ServiceKind::Append;
    if (services.synchronized_lds_store_pcs.contains(in.pc)) return ServiceKind::LdsStore;
    if (services.lds_fminmax_pcs.contains(in.pc)) return ServiceKind::LdsFminmax;
    if (in.fmt == Rdna2Format::DS && in.opcode == 0x35) return ServiceKind::Swizzle;
    if (in.fmt == Rdna2Format::DS && in.opcode == kDsOpcodeBpermuteB32)
        return ServiceKind::Bpermute;
    if (services.fragment_dpp_min_row_shr_pcs.contains(in.pc)) {
        if (diagnostics_enabled())
            std::fprintf(stderr,
                         "[graphics-cfg-dpp-min-row-shr] "
                         "pc=%u vgpr=v%d amount=%u\n",
                         in.pc, in.dst.value, static_cast<uint32_t>(in.dpp_ctrl - 0x110u));
        return ServiceKind::FragmentDppMinRowShr;
    }
    if (services.compute_dpp_row_shr_pcs.contains(in.pc)) {
        if (diagnostics_enabled())
            std::fprintf(stderr,
                         "[compute-cfg-dpp-add-row-shr] "
                         "pc=%u vgpr=v%d amount=%u\n",
                         in.pc, in.dst.value, static_cast<uint32_t>(in.dpp_ctrl - 0x110u));
        return ServiceKind::ComputeDppRowShr;
    }
    if (cross_lane.quad_or.contains(in.pc)) return ServiceKind::ComputeDppQuadOr;
    if (services.compute_dpp_row_ror8_pcs.contains(in.pc)) {
        if (diagnostics_enabled())
            std::fprintf(stderr,
                         "[compute-cfg-dpp-row-ror8] "
                         "pc=%u op=%u dst=v%d src0=v%d src1=v%d\n",
                         in.pc, static_cast<uint32_t>(dpp_row_ror8_op(in)), in.dst.value,
                         in.src[0].value, in.n_src > 1 ? in.src[1].value : -1);
        return ServiceKind::ComputeDppRowRor8;
    }
    if (services.compute_dpp_add_row_mask_pcs.contains(in.pc)) {
        if (diagnostics_enabled())
            std::fprintf(stderr,
                         "[compute-cfg-dpp-add-row-mask] "
                         "pc=%u dst=v%d src1=v%d row_mask=0x%x\n",
                         in.pc, in.dst.value, in.src[1].value, in.dpp_row_mask);
        return ServiceKind::ComputeDppAddRowMask;
    }
    return ServiceKind::Count;
}

ServiceKind select_wave_scalar(const DispatchEmission& e, const RegState& state,
                               const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& proofs = e.plan.validity.at_pc;
    const auto& recognize = e.recognize;
    const auto& storage = e.plan.storage;
    if (services.packet_wqm_event_for_pc.contains(in.pc) &&
        (b.is_fragment_packet() || proofs.portable_wqm.contains(in.pc)))
        return ServiceKind::PacketWqm;
    if (recognize.portable_mask_reduction_candidate(in) && proofs.mask_reduction.contains(in.pc))
        return ServiceKind::MaskReduction;
    if (recognize.portable_mask_ffbh_candidate(in) && !state.sreg.contains(in.src[0].value) &&
        !state.sreg_input.contains(in.src[0].value)) {
        const int source = in.src[0].value;
        const bool source_is_b64_base =
            state.sreg_bool.contains(source) && !state.sreg_bool_b32.contains(source);
        const bool previous_is_b64_base = source > 0 && state.sreg_bool.contains(source - 1) &&
                                          !state.sreg_bool_b32.contains(source - 1);
        if (source_is_b64_base || previous_is_b64_base) {
            if (diagnostics_enabled())
                std::fprintf(stderr, "[compute-cfg-mask-ffbh] pc=%u source=s%d half=%u\n", in.pc,
                             source, source_is_b64_base ? 0u : 1u);
            return ServiceKind::MaskFfbh;
        }
    }
    if (recognize.portable_vcc_half_move_candidate(in) &&
        services.portable_mask_ffbh_event_for_pc.contains(in.pc) && state.vcc &&
        !state.sreg.contains(in.src[0].value))
        return ServiceKind::MaskFfbh;
    if (services.portable_readfirstlane_event_for_pc.contains(in.pc))
        return ServiceKind::Readfirstlane;
    if (services.portable_readlane_event_for_pc.contains(in.pc) &&
        !storage.spill_vgprs.contains(in.src[0].value) &&
        !state.vgpr_lane_slots.contains(in.src[0].value) &&
        !state.vgpr_lane_mask_slots.contains(in.src[0].value)) {
        if (diagnostics_enabled())
            std::fprintf(stderr,
                         "[compute-cfg-portable-readlane] program=0x%llx "
                         "pc=%u dst=s%d src=v%d\n",
                         (unsigned long long)b.diagnostic.program_address, in.pc, in.dst.value,
                         in.src[0].value);
        return ServiceKind::Readlane;
    }
    return ServiceKind::Count;
}

ServiceKind select_mask_compare(const DispatchEmission& e, const RegState& state,
                                const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& proofs = e.plan.validity.at_pc;
    const auto& recognize = e.recognize;
    const int mask_compare_source = recognize.mask_zero_compare_candidate_source(in);
    if (mask_compare_source >= 0 && mask_zero_compare_is_proven(e, in) &&
        mask_zero_compare_value(b, state, mask_compare_source)) {
        if (diagnostics_enabled())
            std::fprintf(stderr, "[compute-mask-compare] pc=%u source=s%d op=0x%x\n", in.pc,
                         mask_compare_source, in.opcode);
        return ServiceKind::MaskZeroCompare;
    }
    const int exec_saved_mask_source = recognize.exec_saved_mask_compare_source(in);
    if (exec_saved_mask_source >= 0 && proofs.exec_saved_compare.contains(in.pc) &&
        state.sreg_bool.contains(exec_saved_mask_source)) {
        if (diagnostics_enabled())
            std::fprintf(stderr,
                         "[compute-exec-saved-mask-compare] "
                         "pc=%u source=s%d op=0x%x\n",
                         in.pc, exec_saved_mask_source, in.opcode);
        return ServiceKind::ExecSavedMaskCompare;
    }
    const auto saved_pair_sources = recognize.saved_mask_pair_compare_sources(in);
    if (saved_pair_sources[0] >= 0 && proofs.saved_mask_pair_compare.contains(in.pc) &&
        saved_pair_mask(state, saved_pair_sources[0]) &&
        saved_pair_mask(state, saved_pair_sources[1])) {
        if (diagnostics_enabled())
            std::fprintf(stderr,
                         "[%s-saved-mask-pair-compare] "
                         "pc=%u sources=s[%d:%d],s[%d:%d] op=0x%x\n",
                         b.is_compute ? "compute" : "graphics", in.pc, saved_pair_sources[0],
                         saved_pair_sources[0] + 1, saved_pair_sources[1],
                         saved_pair_sources[1] + 1, in.opcode);
        return ServiceKind::SavedMaskPairCompare;
    }
    const int vopc_mask_compare_source = recognize.vopc_mask_zero_compare_source(in);
    if (vopc_mask_compare_source >= 0 && (state.sreg_bool.contains(vopc_mask_compare_source) ||
                                          (vopc_mask_compare_source == 106 && state.vcc))) {
        if (diagnostics_enabled())
            std::fprintf(stderr, "[compute-vopc-mask-compare] pc=%u source=s%d op=0x%x\n", in.pc,
                         vopc_mask_compare_source, in.opcode);
        return ServiceKind::VopcMaskZeroCompare;
    }
    if (recognize.vopc_compares_two_masks(in)) return ServiceKind::VopcMaskZeroCompare;
    return ServiceKind::Count;
}

// The first service that `in` needs, in the order the dispatcher has always asked, or Count.
ServiceKind select_service(const DispatchEmission& e, const CrossLaneServices& cross_lane,
                           const RegState& state, const Rdna2Inst& in) {
    if (e.plan.shape.has_guest_barrier && is_guest_barrier(in)) return ServiceKind::GuestBarrier;
    ServiceKind kind = select_lane_service(e, cross_lane, state, in);
    if (kind == ServiceKind::Count) kind = select_wave_scalar(e, state, in);
    if (kind == ServiceKind::Count) kind = select_mask_compare(e, state, in);
    return kind;
}

// Leaves only the proven mask as the operand of a scalar mask reduction.
bool expose_proven_mask(const DispatchEmission& e, RegState& state, const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& recognize = e.recognize;
    const int source = recognize.wave64_mask_reduction_source(in);
    const bool mask_available = source == 126   ? state.exec != 0
                                : source == 106 ? state.vcc != 0
                                                : state.sreg_bool.contains(source);
    if (source < 0 || !mask_available)
        return reject_cfg(b, in.pc, "proven mask reduction missing mask state");
    // The dispatcher persists the physical SGPR file and Bool-domain masks in
    // separate function variables.  At this exact MUST-proven consumer, the u32
    // pair is only a synthetic placeholder from an earlier scalar lifetime; leave
    // the generic S_FF1/S_BCNT ambiguity guard intact and expose the proven mask by
    // removing only those two stale data views.
    for (int reg = source; reg <= source + 1; ++reg) {
        state.sreg.erase(reg);
        state.sreg_input.erase(reg);
        state.sreg_srt.erase(reg);
    }
    return true;
}

bool record_ngg_probe(DispatchEmission& e, const RegState& state, const Rdna2Inst& in,
                      uint32_t trace_entry_exec) {
    auto& b = e.b;
    const auto value = state.vreg.find(static_cast<int>(b.ngg_probe_trace_vgpr));
    if (value == state.vreg.end()) return reject_cfg(b, in.pc, "ngg trace missing VGPR");
    b.store_output_word(value->second, kNggTraceProbeWords, kNggTraceValueWord, trace_entry_exec);
    b.store_output_word(b.uconst(1), kNggTraceProbeWords, kNggTraceHitWord, trace_entry_exec);
    b.ngg_probe_trace_seen = true;
    return true;
}

void report_unlowered(const DispatchEmission& e, const RegState& state, const Rdna2Inst& in,
                      bool handled) {
    auto& b = e.b;
    // NOT gated on PROSPER_DBG. log_recompile_diagnostic gates its own PRINTING
    // on that variable and additionally RECORDS the reason for the unconditional
    // `[compute] skip unsupported program 0x… reason=…` line. An outer gate here
    // therefore suppressed the recording too, which is why five GTA V programs
    // reported reason=unrecorded while their cause existed and was formatted.
    // The raw INSTRUCTION WORDS, because without them this line cannot be acted
    // on. `fmt` and `op` are our decoder's own labels, so they identify the
    // instruction only if you already trust the decode -- and a reject is
    // precisely the case where you should not. The word is ground truth and
    // names the instruction in one command:
    //     llvm-mc -arch=amdgcn -mcpu=gfx1010 -show-encoding
    // assemble the candidate and compare, exactly as #2275 identified the image
    // atomics and #2309 identified s_cbranch_vccz from `bf860051`.
    // Its sibling at the ALU reject site already prints these; this one did not,
    // so half the rejects from a run were unidentifiable and the two diagnostics
    // could not be compared (#2309).
    // `mode` as at the ALU reject site (#2412): `unknown-encoding` means no
    // lowering exists and one must be written; `unresolved-operand` means the
    // lowering ran and could not resolve an operand or a resource-table
    // descriptor. Without it a census cannot tell "implement this" from
    // "this instruction is fine, its descriptor is not".
    const bool named_refusal = b.stage_reject_pc == in.pc && !b.stage_reject_reason.empty();
    log_recompile_diagnostic(
        b.diagnostic, "cfg-recompile-reject", "terminal",
        "mode=%s pc=%u words=%s len=%u fmt=%d op=0x%x%s%s%s",
        handled ? "unresolved-operand" : "unknown-encoding", in.pc, reject_words_text(in).c_str(),
        in.len_dwords, static_cast<int>(in.fmt), in.opcode, named_refusal ? " reason=" : "",
        named_refusal ? b.stage_reject_reason.c_str() : "",
        named_refusal || !handled ? "" : unresolved_operand_text(b, state, in).c_str());
}

bool emit_ordinary(DispatchEmission& e, CrossLaneServices& cross_lane, RegState& state,
                   const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& validity = e.plan.validity;
    const auto& request = e.request;
    const bool arbitrary_reload =
        validity.at_pc.addtid_reload_arbitrary.contains(in.pc) &&
        admit_arbitrary_placeholder_read(b, in.pc, ArbitraryPlaceholderRead::SpillReload,
                                         {{PlaceholderOrigin::Unloaded,
                                           {PlaceholderFile::AddtidSlot, int(in.literal)}}});
    if (e.plan.addtid_slots.unproven_reloads.contains(in.pc) && !arbitrary_reload)
        return reject_cfg(b, in.pc, "addtid-reload-without-a-proven-spill");
    if (validity.at_pc.addtid_reload.contains(in.pc) || arbitrary_reload)
        state.proven_addtid_reload = in.pc;
    if (reads_lost_word(b, state, in)) return reject_cfg(b, in.pc, "defined-word-not-kept");
    if (const auto key = e.plan.buffer_keys.find(in.pc); key != e.plan.buffer_keys.end())
        for (int word = 0; word < 4; ++word)
            state.sreg_srt[in.src[in.fmt == Rdna2Format::SMEM ? 0 : 1].value + word] = key->second;
    bool ok = true;
    // CMPX may narrow EXEC while emitting this instruction. A reached-lane trace
    // records the post-instruction VGPR under the entry EXEC, not the new mask.
    const uint32_t trace_entry_exec = state.exec_narrowed ? state.exec : 0;
    take_mask_words(b, state, in);
    prepare_saved_mask_word_write(b, state, in);
    const SavedB64MaskSnapshot saved_masks = snapshot_saved_b64_masks(b, state, in);
    // Owned packet services handle original guest resource/numeric instructions at
    // this exact dispatcher boundary. Native paths have no callback and keep their
    // old lowering. Services do not bypass scalar lifetime invalidation below.
    const int packet_handled =
        request.packet_instruction ? request.packet_instruction(state, in) : 0;
    if (packet_handled < 0) return reject_cfg(b, in.pc, "packet-owned-service-emission");
    const bool handled =
        packet_handled > 0 || emit_alu(b, state, in, ok, request.allow_exec_update, &request.safe,
                                       request.allow_smem, request.rt, /*allow_wave*/ false);
    if (handled && ok)
        record_scalar_write(state, in, allows_compute_scalar_vcc_bridge(b), saved_masks);
    publish_parked_reload(b, state, in);
    if (handled && ok) retain_saved_mask_words(b, state, in);
    // The word lost before this case is gone, whether or not a dword stands for the new one
    // (s_getpc_b64 leaves none, and its table load needs none).
    if (handled && ok && !(state.lost_scalars.empty() && state.arbitrary_scalars.empty()))
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            for (uint32_t k = 0; k < width; ++k) {
                state.lost_scalars.erase(base + static_cast<int>(k));
                state.arbitrary_scalars.erase(base + static_cast<int>(k));
            }
        });
    // What the analysis says of the word counts only while prosper holds that word as a dword.
    if (const auto after = validity.arbitrary_after.find(in.pc);
        handled && ok && after != validity.arbitrary_after.end()) {
        for (const int reg : after->second.scalars)
            if (state.sreg.contains(reg) && !state.sreg_bool.contains(reg) &&
                !scalar_word_lost(state, reg))
                state.arbitrary_scalars.insert(reg);
        for (const auto& slot : after->second.slots) {
            const auto lanes = state.vgpr_lane_slots.find(slot.first);
            if (lanes != state.vgpr_lane_slots.end() && lanes->second.contains(slot.second))
                state.arbitrary_slots.insert(slot);
        }
    }
    if (handled && ok) restore_active_vector_instruction(validity.exec_vectors_after, in, state);
    if (const auto scoped = validity.exec_scalars_after.find(in.pc);
        handled && ok && scoped != validity.exec_scalars_after.end())
        for (const int reg : scoped->second) scope_scalar_to_exec(state, reg);
    // The marks of the VGPR name one EXEC; the analysis knows every EXEC its lanes were written in.
    if (handled && ok && validity.at_pc.first_lane_defined.contains(in.pc) &&
        holds_first_lanes_value(b, state, in)) {
        state.sreg_merge_placeholder.erase(in.dst.value);
        state.sreg_loop_blanket.erase(in.dst.value);
        state.sreg_exec_scopes.erase(in.dst.value);
    }
    if (handled && ok) {
        cross_lane.raw_masks.expire(state, in);
        cross_lane.raw_masks.stage(b, state, in);
    }
    if (handled && ok && in.pc == b.ngg_probe_trace_pc &&
        !record_ngg_probe(e, state, in, trace_entry_exec))
        return false;
    if (!handled || !ok) {
        report_unlowered(e, state, in, handled);
        return false;
    }
    return true;
}

bool vote_native_b32_scc(SpirvCompute& b, RegState& state, const Rdna2Inst& in) {
    const auto result = state.sreg_bool.find(in.dst.value);
    if (result == state.sreg_bool.end() || !state.sreg_bool_b32.contains(in.dst.value))
        return reject_cfg(b, in.pc, "missing-b32-mask-scc-source");
    state.scc = b.native_wave_any(result->second);
    return true;
}

}   // namespace

bool walk_block(DispatchEmission& e, CrossLaneServices& cross_lane, RegState& state, uint32_t block,
                BlockEnd& end) {
    auto& b = e.b;
    const auto& ins = e.request.ins;
    const auto& services = e.plan.services;
    const auto& proofs = e.plan.validity.at_pc;
    const auto& recognize = e.recognize;
    const auto& request = e.request;
    const uint32_t lo = e.plan.blocks.starts[block];
    const uint32_t hi =
        block + 1 < e.plan.blocks.starts.size() ? e.plan.blocks.starts[block + 1] : UINT32_MAX;
    for (const auto& in : ins) {
        if (in.pc < lo || in.pc >= hi) continue;
        b.dispatcher_pc = in.pc;
        if (const char* gap = prepare_portable_mask_common_sources(
                b, state, in, b.portable_mask_common_partial_entry))
            return reject_cfg(b, in.pc, gap);
        if (request.packet_definedness) request.packet_definedness->instruction(b, state, in);
        if (recognize.cfg_terminator(in)) {
            end.terminator = &in;
            break;
        }
        const ServiceKind kind = select_service(e, cross_lane, state, in);
        if (kind != ServiceKind::Count) {
            end.select(kind, in);
            break;
        }
        if (in.fmt == Rdna2Format::EXP) {
            if (!request.exp_fn(state, in)) return reject_cfg(b, in.pc, "export");
            continue;
        }
        if (proofs.mask_reduction.contains(in.pc) && !expose_proven_mask(e, state, in))
            return false;
        if (!emit_ordinary(e, cross_lane, state, in)) return false;
        // Ordinary scalar B64 logicals already produced an exact nonzero SCC id above.
        // Only divert the mask-domain form, whose cross-wave SCC is deliberately poisoned.
        if (services.b64_mask_scc_vote_pcs.contains(in.pc) && !state.scc) {
            end.select(ServiceKind::B64MaskSccVote, in);
            break;
        }
        if (!state.scc && services.native_b32_mask_scc_vote_pcs.contains(in.pc) &&
            !vote_native_b32_scc(b, state, in))
            return false;
    }
    return true;
}

}   // namespace prosper::gpu::dispatcher
