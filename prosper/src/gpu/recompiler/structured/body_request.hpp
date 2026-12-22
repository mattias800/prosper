#pragma once
// body_request.hpp -- the arguments of one emit_body call, as one value its route units share.
#include "gpu/recompiler/rdna2_cfg_barrier_phases.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_set>
#include <vector>

namespace prosper::gpu::structured {

struct BodyRequest {
    const std::vector<Rdna2Inst>& ins;
    // Branches the caller proved safe to linearize.
    const std::unordered_set<uint32_t>& safe;
    const ShaderResourceTable* rt;
    bool allow_exec_update, allow_smem;
    const std::function<bool(RegState&, const Rdna2Inst&)>& exp_fn;
    const uint32_t* code;
    size_t dwords;
    // Whole-program liveness, also when `ins` is only one barrier phase of the program.
    const std::unordered_set<uint32_t>& dead_masks;
    bool allow_cfg_dispatcher;
    uint32_t initial_dispatch_active;
    bool force_barrier_phases, force_lds_fminmax_dispatcher;
};

// Emits the whole request through the CFG dispatcher.
bool dispatch_body(SpirvCompute& b, RegState& rs, const BodyRequest& q,
                   bool synchronize_lds_fminmax = false);
// Emits the whole request again, this time split at its guest barriers.
bool retry_in_barrier_phases(SpirvCompute& b, RegState& rs, const BodyRequest& q);

// Cross-lane operations that a compute program can only run in a common phase of the dispatcher,
// because the host subgroup is not one exact guest wave.
struct DispatcherServices {
    bool mask_reduction = false, readfirstlane = false, bpermute = false;
    bool row_integer = false, row_fadd = false;
    bool any() const {
        return mask_reduction || readfirstlane || bpermute || row_integer || row_fadd;
    }
};
DispatcherServices find_dispatcher_services(const SpirvCompute& b,
                                            const std::vector<Rdna2Inst>& ins);

// Emits instructions [begin, end) as one unguarded phase.
using EmitPhase = std::function<bool(size_t begin, size_t end)>;
// Emits every barrier-free phase as its own region, with the guest barriers between them.
bool emit_barrier_phases(SpirvCompute& b, RegState& rs, const BodyRequest& q,
                         const BarrierPhasedCompute& phased, const DispatcherServices& services,
                         const EmitPhase& emit_unguarded_phase);

}   // namespace prosper::gpu::structured
