// dispatch_case.hpp -- one dispatch group, and the switch that runs them all.
//
// A case loads the persisted registers, emits its guest blocks, publishes the operands of the
// service that ends it, stores the registers and selects the next case.
#pragma once

#include "gpu/recompiler/dispatcher/dispatch_emission.hpp"
#include "gpu/recompiler/ir/cfg/service_census.hpp"

#include <cstdint>
#include <span>

namespace prosper::gpu::dispatcher {

struct CrossLaneServices;
using ir::cfg::ServiceKind;

// Why a guest block stopped. At most one of the two is set; neither means it falls through.
struct BlockEnd {
    const Rdna2Inst* terminator = nullptr;
    const Rdna2Inst* service = nullptr;
    ServiceKind kind = ServiceKind::Count;

    void select(ServiceKind k, const Rdna2Inst& in) {
        kind = k;
        service = &in;
    }
};

// Emits the instructions of `block` into the current case.
bool walk_block(DispatchEmission& e, CrossLaneServices& cross_lane, RegState& state, uint32_t block,
                BlockEnd& end);
// Hands the selected service its operands, or resolves it here when the case itself can.
bool publish_service(DispatchEmission& e, CrossLaneServices& cross_lane, RegState& state,
                     const BlockEnd& end);
// Stores the next case, or marks the invocation finished.
bool emit_case_exit(DispatchEmission& e, const CrossLaneServices& cross_lane, const RegState& state,
                    uint32_t dispatch, const BlockEnd& end);
// One dispatch group, whichever form the region takes: loads the registers, emits the blocks,
// publishes the service, stores the registers and selects the next group. `end` is how it stopped.
bool emit_group(DispatchEmission& e, CrossLaneServices& cross_lane,
                ir::cfg::ServiceObservation& observation, uint32_t dispatch, BlockEnd& end);
// Emits every case; labels[i] is the label of dispatch group i.
bool emit_cases(DispatchEmission& e, CrossLaneServices& cross_lane,
                ir::cfg::ServiceObservation& observation, std::span<const uint32_t> labels,
                uint32_t switch_merge);

}   // namespace prosper::gpu::dispatcher
