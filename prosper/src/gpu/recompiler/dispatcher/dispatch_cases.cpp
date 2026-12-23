// dispatch_cases.cpp -- one switch case per dispatch group.
#include "gpu/recompiler/dispatcher/dispatch_case.hpp"
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_dpp_quad_or.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"

namespace prosper::gpu::dispatcher {
namespace {

ir::cfg::SelectedServicePointers selected(const BlockEnd& end) {
    ir::cfg::SelectedServicePointers pointers{};
    if (end.service) pointers[static_cast<size_t>(end.kind)] = end.service;
    return pointers;
}

}   // namespace

bool publish_service(DispatchEmission& e, CrossLaneServices& cross_lane, RegState& state,
                     const BlockEnd& end) {
    if (!end.service) return true;
    const auto& in = *end.service;
    switch (end.kind) {
        case ServiceKind::Mbcnt: return cross_lane.mbcnt.publish(e, state, in);
        case ServiceKind::Append: return cross_lane.append.publish(e, state, in);
        case ServiceKind::LdsStore: return cross_lane.lds_store.publish(e, state, in);
        case ServiceKind::LdsFminmax: return cross_lane.lds_fminmax.publish(e, state, in);
        case ServiceKind::Swizzle: return cross_lane.swizzle.publish(e, state, in);
        case ServiceKind::Bpermute: return cross_lane.bpermute.publish(e, state, in);
        case ServiceKind::FragmentDppMinRowShr:
            return cross_lane.dpp_min_row_shr.publish(e, state, in);
        case ServiceKind::ComputeDppRowShr: return cross_lane.dpp_row_shr.publish(e, state, in);
        case ServiceKind::ComputeDppRowRor8: return cross_lane.dpp_row_ror8.publish(e, state, in);
        case ServiceKind::ComputeDppQuadOr:
            return cross_lane.quad_or.publish(e.b, state, in) ||
                   reject_cfg(e.b, in.pc, "dpp-quad-or-source-provenance");
        case ServiceKind::ComputeDppAddRowMask: return emit_dpp_add_row_mask(e, state, in);
        case ServiceKind::MaskFfbh: return cross_lane.mask_ffbh.publish(e, state, in);
        case ServiceKind::MaskReduction: return cross_lane.mask_reduction.publish(e, state, in);
        case ServiceKind::PacketWqm:
            return cross_lane.packet_wqm.publish(e, state, in, cross_lane.raw_masks);
        case ServiceKind::Readlane: return cross_lane.readlane.publish(e, state, in);
        case ServiceKind::Readfirstlane: return cross_lane.readfirstlane.publish(e, state, in);
        case ServiceKind::MaskZeroCompare:
            return emit_mask_zero_compare(e, cross_lane.votes, state, in);
        case ServiceKind::ExecSavedMaskCompare:
            return emit_exec_saved_mask_compare(e, cross_lane.votes, state, in);
        case ServiceKind::SavedMaskPairCompare:
            return cross_lane.saved_mask_pairs.publish(e, state, in, cross_lane.votes);
        case ServiceKind::VopcMaskZeroCompare:
            return emit_vopc_mask_zero_compare(e, cross_lane.votes, state, in);
        case ServiceKind::B64MaskSccVote:
            return emit_b64_mask_scc_vote(e, cross_lane.votes, state, in);
        case ServiceKind::Count: break;
    }
    return false;
}

bool emit_group(DispatchEmission& e, CrossLaneServices& cross_lane,
                ir::cfg::ServiceObservation& observation, uint32_t dispatch, BlockEnd& end) {
    const auto& blocks = e.plan.blocks;
    const auto& groups = e.plan.groups;
    const uint32_t entry_block = groups.blocks[dispatch].front();
    RegState state = load_state(e, dispatch);
    state.sreg_written = groups.scalar_may_write_in[entry_block];
    for (int reg : state.sreg_written) state.sreg_input.erase(reg);
    for (int reg : e.plan.registers.direct_descriptor_sregs)
        if (!state.sreg_written.contains(reg)) state.sreg.erase(reg);
    for (const uint32_t block : groups.blocks[dispatch]) {
        end = {};
        if (!walk_block(e, cross_lane, state, block, end)) return false;
        observation.block(dispatch, blocks.starts[block], selected(end));
        // Group construction admits only one-successor plain blocks before the tail, so an
        // unconditional guest branch between two members costs no dispatcher round-trip.
        const bool leaves =
            end.service ||
            (end.terminator && (end.terminator->is_end || end.terminator->opcode != 0x02));
        if (leaves && block != groups.blocks[dispatch].back())
            return reject_cfg(e.b, blocks.starts[block], "invalid-fused-block");
    }
    observation.group(dispatch, selected(end));
    if (!publish_service(e, cross_lane, state, end)) return false;
    save_state(e, state, dispatch);
    return emit_case_exit(e, cross_lane, state, dispatch, end);
}

bool emit_cases(DispatchEmission& e, CrossLaneServices& cross_lane,
                ir::cfg::ServiceObservation& observation, std::span<const uint32_t> labels,
                uint32_t switch_merge) {
    for (uint32_t dispatch = 0; dispatch < e.plan.groups.blocks.size(); ++dispatch) {
        e.b.emit_label(labels[dispatch]);
        BlockEnd end;
        if (!emit_group(e, cross_lane, observation, dispatch, end)) return false;
        e.b.emit_branch(switch_merge);
    }
    observation.complete();
    return true;
}

}   // namespace prosper::gpu::dispatcher
