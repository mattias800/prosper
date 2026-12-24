// dispatch_shape.cpp -- which kind of dispatcher a region needs, and its Workgroup scratch layout.
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/dispatcher/service_recognizers.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <string>
#include <algorithm>
#include <cstdlib>

namespace prosper::gpu::dispatcher {

bool reject_cfg(const SpirvCompute& b, uint32_t pc, const char* reason) {
    log_recompile_diagnostic(b.diagnostic,
                             b.is_compute ? "compute-cfg-reject" : "graphics-cfg-reject",
                             "terminal", "pc=%u reason=%s", pc, reason);
    b.dispatcher_refusal = "pc=" + std::to_string(pc) + " reason=" + reason;
    return false;
}

bool plan_shape(const SpirvCompute& b, const DispatchRequest& request, bool quad_or_present,
                DispatchShape& shape) {
    const auto& ins = request.ins;
    for (const auto& in : ins)
        if (in.is_end) {
            shape.end_pc = in.pc;
            break;
        }
    if (shape.end_pc == UINT32_MAX) return false;
    if (b.has_workgroup_execution() &&
        ((b.wave_size != 32 && b.wave_size != 64) || !b.local_count || b.local_count > 1024))
        return false;
    shape.has_synchronized_lds_store =
        request.synchronize_lds_fminmax && !b.atomicized_lds_store_pcs.empty();
    shape.has_synchronized_lds_fminmax =
        request.synchronize_lds_fminmax &&
        std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
            return in.fmt == Rdna2Format::DS && !in.ds_gds &&
                   (in.opcode == kDsOpcodeMinF32 || in.opcode == kDsOpcodeMaxF32);
        });
    // The float-atomic event is bracketed by Workgroup barriers. Keep even an exact native subgroup
    // on the common dispatcher path so lane zero's ordinary initializer stores are published before
    // the first CAS and the final CAS completes before the later gather. Admission limits this
    // synthesized ordering to one guest wave, so ended/trapped lanes can safely remain participants.
    shape.wave_count =
        b.has_workgroup_execution() ? (b.local_count + b.wave_size - 1) / b.wave_size : 0;
    const bool one_case_holds_the_group =
        b.native_subgroup_size && shape.wave_count == 1 && !request.initial_active;
    shape.has_guest_barrier = b.is_compute && b.has_workgroup_execution() && !b.ngg_private_lds &&
                              !one_case_holds_the_group &&
                              std::ranges::any_of(ins, is_guest_barrier);
    shape.direct_dispatch = (shape.graphics || b.native_subgroup_size) &&
                            !shape.has_guest_barrier && !shape.has_synchronized_lds_store &&
                            !shape.has_synchronized_lds_fminmax && !quad_or_present;
    shape.compute_scalar_vcc_bridge = allows_compute_scalar_vcc_bridge(b);
    shape.padded_lanes = shape.wave_count * b.wave_size;
    return true;
}

ScratchLayout plan_scratch(const SpirvCompute& b, const DispatchShape& shape,
                           const ServicePlan& services, bool packet_definedness) {
    ScratchLayout scratch;
    // Portable gathers need a full-width value beside an event/EXEC word for every invocation.
    // The first plane remains reusable by MBCNT/votes after each service's trailing barrier.
    scratch.dpp_value_base = 0;
    scratch.dpp_metadata_base = shape.padded_lanes;
    scratch.wave_result_base =
        shape.padded_lanes +
        ((services.has_portable_compute_dpp || services.has_portable_compute_bpermute ||
          !services.portable_readfirstlane_event_for_pc.empty())
             ? shape.padded_lanes
             : 0u);
    scratch.group_active_slot = scratch.wave_result_base + shape.wave_count;
    scratch.raw_mask_result_base =
        scratch.group_active_slot + 1 + (packet_definedness ? b.local_count : 0u);
    return scratch;
}

}   // namespace prosper::gpu::dispatcher
