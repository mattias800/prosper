// cross_lane_services.cpp -- runs all services in their one fixed order.
//
// The order is part of the emitted module. It also matters between phases, because they reuse the
// same Workgroup scratch array.
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_dpp_quad_or.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"

namespace prosper::gpu::dispatcher {

void CrossLaneServices::declare(DispatchEmission& e) {
    auto& b = e.b;
    votes.declare(e);
    mbcnt.declare(e);
    append.declare(e);
    lds_store.declare(e);
    lds_fminmax.declare(e);
    swizzle.declare(e);
    bpermute.declare(e);
    saved_mask_pairs.declare(e);
    dpp_min_row_shr.declare(e);
    dpp_row_shr.declare(e);
    dpp_row_ror8.declare(e);
    quad_or.begin(b, e.ptr_bool, e.ptr_u32);
    raw_masks.begin(b, e.plan.scratch.raw_mask_result_base);
    mask_ffbh.declare(e);
    mask_shift.declare(e);
    mask_reduction.declare(e);
    packet_wqm.declare(e);
    readlane.declare(e);
    readfirstlane.declare(e);
}

void CrossLaneServices::initialize(DispatchEmission& e) const {
    auto& b = e.b;
    lds_store.initialize(e);
    lds_fminmax.initialize(e);
    swizzle.initialize(e);
    bpermute.initialize(e);
    saved_mask_pairs.initialize(e);
    dpp_min_row_shr.initialize(e);
    dpp_row_shr.initialize(e);
    quad_or.reset(b);
    dpp_row_ror8.initialize(e);
    mask_ffbh.initialize(e);
    mask_shift.initialize(e);
    mask_reduction.initialize(e);
    packet_wqm.initialize(e);
    readlane.initialize(e);
    readfirstlane.initialize(e);
}

void CrossLaneServices::reset(DispatchEmission& e) const {
    auto& b = e.b;
    // With an exact native subgroup, one host subgroup is one guest wave and its scalar PC is
    // uniform.  Cross-lane operations can therefore execute directly in their switch case.  The
    // old publish/merge phase remains necessary only for the portable workgroup-scratch fallback;
    // resetting all of its mailboxes on every native dispatcher iteration was a surprisingly large
    // SALU/function-memory tax for branch-heavy kernels.
    if (!e.plan.shape.direct_dispatch) {
        votes.reset(e);
        mbcnt.reset(e);
        append.reset(e);
    }
    lds_fminmax.reset(e);
    lds_store.reset(e);
    swizzle.reset(e);
    bpermute.reset(e);
    saved_mask_pairs.reset(e);
    dpp_min_row_shr.reset(e);
    dpp_row_shr.reset(e);
    quad_or.reset(b);
    dpp_row_ror8.reset(e);
    raw_masks.reset(b);
    mask_ffbh.reset(e);
    mask_shift.reset(e);
    mask_reduction.reset(e);
    packet_wqm.reset(e);
    readlane.reset(e);
    readfirstlane.reset(e);
}

bool CrossLaneServices::emit_subgroup_phases(DispatchEmission& e) const {
    swizzle.emit_phase(e);
    bpermute.emit_phase(e);
    if (!saved_mask_pairs.emit_phase(e)) return false;
    if (!dpp_min_row_shr.emit_phase(e)) return false;
    return true;
}

void CrossLaneServices::emit_subgroup_phase(DispatchEmission& e, ir::cfg::ServiceKind kind) const {
    if (kind == ir::cfg::ServiceKind::Swizzle) swizzle.emit_phase(e);
    if (kind == ir::cfg::ServiceKind::Bpermute) bpermute.emit_phase(e);
}

bool CrossLaneServices::emit_workgroup_phases(DispatchEmission& e, uint32_t& group_active) const {
    auto& b = e.b;
    const auto& scratch = e.plan.scratch;
    lds_store.emit_phase(e);
    lds_fminmax.emit_phase(e);
    if (!dpp_row_shr.emit_phase(e)) return false;
    if (!quad_or.emit_phase(b, scratch.dpp_value_base, scratch.dpp_metadata_base, e.vars.vgprs,
                            e.vars.lane_words, e.vars.lane_masks))
        return reject_cfg(b, 0, "missing-dpp-quad-or-dst");
    if (!dpp_row_ror8.emit_phase(e)) return false;
    const WavePosition at = wave_position(b);
    if (!packet_wqm.emit_phase(e)) return false;
    raw_masks.phase(b, e.vars.sgprs, e.vars.masks);
    if (!mask_reduction.emit_phase(e, at)) return false;
    if (!mask_ffbh.emit_phase(e, at)) return false;
    if (!mask_shift.emit_phase(e, at)) return false;
    if (!readfirstlane.emit_phase(e, at)) return false;
    if (!readlane.emit_phase(e)) return false;
    mbcnt.emit_phase(e, at);
    append.emit_phase(e, at);
    group_active = votes.emit_phase(e);
    return true;
}

}   // namespace prosper::gpu::dispatcher
