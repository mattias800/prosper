// register_results.cpp -- how a service writes its result back to the persisted registers.
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"

namespace prosper::gpu::dispatcher {

WavePosition wave_position(SpirvCompute& b) {
    WavePosition at;
    at.wave = b.ibin(Op_ShiftRightLogical, b.linear_localid, b.uconst(b.wave_size == 32 ? 5u : 6u));
    at.lane = b.ibin(Op_BitwiseAnd, b.linear_localid, b.uconst(b.wave_size - 1));
    return at;
}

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

// Scalar wave services write every replica, independent of EXEC, and invalidate both
// physical halves of overlapping saved B64 masks. Keep the shared destination contract here.
bool store_scalar_wave_result(DispatchEmission& e, uint32_t pending, uint32_t dst, uint32_t result,
                              const std::set<int>& destinations, const char* missing_destination) {
    auto& b = e.b;
    for (int reg : destinations) {
        const auto destination = e.vars.sgprs.find(reg);
        if (destination == e.vars.sgprs.end()) return reject_cfg(b, 0, missing_destination);
        const uint32_t selected =
            b.land(pending, b.ucmp(Op_IEqual, dst, b.uconst(static_cast<uint32_t>(reg))));
        b.store_function(destination->second,
                         b.sel(selected, result, b.load_function(b.t_u32, destination->second)));
    }
    const auto clear_overlapping_masks = [&](const auto& vars) {
        for (const auto& [reg, var] : vars) {
            // Wave32 MUST domains already expire overlapping B64 lifetimes. The adjacent
            // B32 lifetime may remain live and must retain its independently stored bit.
            const uint32_t overlaps =
                b.wave_size == 32
                    ? b.ucmp(Op_IEqual, dst, b.uconst(static_cast<uint32_t>(reg)))
                    : b.lor(b.ucmp(Op_IEqual, dst, b.uconst(static_cast<uint32_t>(reg))),
                            b.ucmp(Op_IEqual, dst, b.uconst(static_cast<uint32_t>(reg + 1))));
            b.store_function(
                var, b.bsel(b.land(pending, overlaps), e.no, b.load_function(b.t_bool, var)));
        }
    };
    clear_overlapping_masks(e.vars.masks);
    clear_overlapping_masks(e.vars.mask_halves);
    return true;
}

}   // namespace prosper::gpu::dispatcher
