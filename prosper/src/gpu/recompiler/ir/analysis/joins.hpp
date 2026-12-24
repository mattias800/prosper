// joins.hpp -- the facts at a block's entry, from the facts at the ends of its predecessors.
#pragma once

#include "gpu/recompiler/ir/analysis/lane_sets.hpp"
#include "gpu/recompiler/ir/analysis/transfer.hpp"

#include <cstdint>
#include <map>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

struct IncomingEdge {
    const FactState* facts = nullptr;
    uint32_t from = 0;   // the predecessor
    LaneSet exec = kNoLanes;   // what EXEC enables at the end of the predecessor
    // The edge is taken only with EXEC empty: s_cbranch_execz taken, s_cbranch_execnz not taken.
    bool exec_empty = false;
    bool back = false;   // the block dominates the predecessor: another pass of its loop
};

struct JoinTarget {
    uint32_t block = 0;
    LaneSet exec = kNoLanes;   // what EXEC enables at the block's entry
    // At a loop's header, by word index: every pass writes the word in all the lanes it has. One
    // fact names one set of lanes, and for these it is the lanes that left the loop.
    const std::vector<bool>* rewritten = nullptr;
    // The masks the block takes from its predecessors, each way in with its own: the set the block
    // knows one by, and by predecessor the set it is there.
    struct MaskPhi {
        LaneSet value = kNoLanes;
        std::map<uint32_t, LaneSet> incoming;
    };
    std::span<const MaskPhi> masks = {};
};

// Joins one word. Three things a plain join of the facts would lose are kept:
//  - on an exec_empty edge every fact confined to E's lanes holds, and with E = W & ~P a fact
//    that holds in P holds in W (P is then all of W);
//  - a fact that covers EXEC on every edge covers the block's own EXEC, whichever value it has
//    there (the block's phi, whose name no predecessor's fact can use);
//  - at a loop's header, a word every pass writes in all the lanes it had is known in the lanes
//    that have left the loop (LaneSets::left_loops), whatever the word was before;
//  - a word known in no set the block can name, but on every edge in the mask that edge brings, is
//    known in that mask (JoinTarget::masks): a loop with several exits, each with the lanes it is
//    leaving with;
//  - a name whose definition does not dominate the block is dropped (LaneSets::valid_at_entry).
WordFact join_word(const LaneSets& lanes, std::span<const IncomingEdge> edges,
                   const JoinTarget& target, size_t index);

}   // namespace prosper::gpu::ir::analysis
