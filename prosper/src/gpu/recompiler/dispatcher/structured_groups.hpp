// structured_groups.hpp -- runs a region's dispatch groups in SPIR-V ifs and loops.
//
// The same groups as the switch form, emitted by the same emit_group and joined by the same
// Function variables. Only the way from one group to the next differs: instead of storing a case
// number and going round the loop, control goes there. The condition is the one the case stored, so
// a wave branches, and leaves a loop, exactly where the switch form would.
#pragma once

#include "gpu/recompiler/dispatcher/region_form.hpp"
#include "gpu/recompiler/ir/cfg/block_structure.hpp"

#include <cstdint>
#include <vector>

namespace prosper::gpu::ir::cfg {
class ServiceObservation;
}

namespace prosper::gpu::dispatcher {

struct CrossLaneServices;
struct DispatchEmission;
class TripBound;

struct StructuredGroups {
    RegionFormRecord form;
    // Per group its successor groups, the taken one first; a group that ends the program goes to
    // the exit, a last node that emits nothing. Valid when form.structured().
    std::vector<std::vector<uint32_t>> successors;
    ir::cfg::BlockStructure structure;
};

// Decides the form of the region `e` is about to emit, before anything of it is emitted.
StructuredGroups plan_structured_groups(const DispatchEmission& e, const TripBound& trip_bound);

// Emits the region; `groups.form.structured()` must hold. False refuses the program, as a refused
// case of the switch form does.
bool emit_structured_groups(DispatchEmission& e, CrossLaneServices& services,
                            ir::cfg::ServiceObservation& observation,
                            const StructuredGroups& groups);

}   // namespace prosper::gpu::dispatcher
