// register_results.cpp -- how a service writes its result back to the persisted registers.
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"

namespace prosper::gpu::dispatcher {

void store_vector_result(DispatchEmission& e, uint32_t pending, uint32_t write, uint32_t dst,
                         uint32_t result) {
    auto& b = e.b;
    const auto is_dst = [&](int reg) {
        return b.ucmp(Op_IEqual, dst, b.uconst(static_cast<uint32_t>(reg)));
    };
    for (const auto& [reg, var] : e.vars.vgprs) {
        const uint32_t selected = b.land(write, is_dst(reg));
        const uint32_t old = b.load_function(b.t_u32, var);
        b.store_function(var, b.sel(selected, result, old));
    }
    for (const auto& [slot, var] : e.vars.lane_words) {
        const uint32_t selected = b.land(pending, is_dst(slot.first));
        const uint32_t old = b.load_function(b.t_u32, var);
        b.store_function(var, b.sel(selected, e.zero, old));
    }
    for (const auto& [slot, var] : e.vars.lane_masks) {
        const uint32_t selected = b.land(pending, is_dst(slot.first));
        const uint32_t old = b.load_function(b.t_bool, var);
        b.store_function(var, b.bsel(selected, e.no, old));
    }
}

void end_lane_slots(const DispatchEmission& e, RegState& state, int dst) {
    for (auto& vg : state.vgpr_lane_slots)
        if (vg.first == dst)
            for (auto& slot : vg.second) slot.second = e.zero;
    for (auto& vg : state.vgpr_lane_mask_slots)
        if (vg.first == dst)
            for (auto& slot : vg.second) slot.second = e.no;
}

}   // namespace prosper::gpu::dispatcher
