#pragma once
// routes.hpp -- the ways emit_body can lay out control flow with structured SPIR-V.
#include "gpu/recompiler/ir/cfg/region_tree.hpp"
#include "gpu/recompiler/ir/cfg/state_placement.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/structured/range_emitter.hpp"

#include <functional>

namespace prosper::gpu::structured {

enum class RouteResult {
    NotTaken,   // nothing was emitted; another route may claim the program
    Emitted,
    Refused,
};

// Emits the program after the loop as a body of its own.
using EmitPostlude =
    std::function<bool(uint32_t exit_pc, const std::unordered_set<uint32_t>& safe)>;
// Claims a program whose one loop is a recognized counted loop.
RouteResult emit_counted_loop_route(RangeEmitter& walk, const CountedLoop& L,
                                    const ir::cfg::StatePlacement& placement,
                                    const EmitPostlude& emit_postlude);
// Every other program: the dispatcher, straight-line code, or nested structured regions.
bool emit_general_body(RangeEmitter& walk, const ir::cfg::StatePlacement& placement,
                       const ir::cfg::RegionPolicy& loop_policy);

}   // namespace prosper::gpu::structured
