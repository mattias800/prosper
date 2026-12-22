// joins.hpp -- the facts at a block's entry, from the facts at the ends of its predecessors.
#pragma once

#include "gpu/recompiler/ir/analysis/lane_sets.hpp"
#include "gpu/recompiler/ir/analysis/transfer.hpp"

#include <cstdint>
#include <span>

namespace prosper::gpu::ir::analysis {

struct IncomingEdge {
    const FactState* facts = nullptr;
    LaneSet exec = kNoLanes;   // what EXEC enables at the end of the predecessor
    // The edge is taken only with EXEC empty: s_cbranch_execz taken, s_cbranch_execnz not taken.
    bool exec_empty = false;
};

struct JoinTarget {
    uint32_t block = 0;
    LaneSet exec = kNoLanes;   // what EXEC enables at the block's entry
};

// Joins one word. Three things a plain join of the facts would lose are kept:
//  - on an exec_empty edge every fact confined to E's lanes holds, and with E = W & ~P a fact
//    that holds in P holds in W (P is then all of W);
//  - a fact that covers EXEC on every edge covers the block's own EXEC, whichever value it has
//    there (the block's phi, whose name no predecessor's fact can use);
//  - a name whose definition does not dominate the block is dropped (LaneSets::valid_at_entry).
WordFact join_word(const LaneSets& lanes, std::span<const IncomingEdge> edges,
                   const JoinTarget& target, size_t index);

}   // namespace prosper::gpu::ir::analysis
