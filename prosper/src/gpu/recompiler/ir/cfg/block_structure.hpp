// block_structure.hpp -- nests a block graph into sequences, ifs and loops from its edges alone.
//
// IR_CONTROL_FLOW_PLAN.md step 11 groundwork. The region tree (region_tree.hpp) also decides what
// the per-invocation emitter may do with a branch, and one refusal makes the whole program
// Unstructured. A dispatcher region needs no such rule: each of its branches is already decided
// for the whole guest wave, so any reducible, properly nested graph can be emitted as SPIR-V
// structured control flow. This answers only that question. Plain data; nothing here emits.
#pragma once

#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace prosper::gpu::ir::cfg {

struct BlockStructure {
    // A block, or a loop named by its header block (which is also the body's first block).
    //
    // An edge to block t from anywhere in a list means, tested in this order: continue when t is
    // the header of the innermost enclosing loop, break when t is that loop's `follow`, the arm
    // when the item has one for that edge, and otherwise what comes next: the following item, or
    // the end of the list and so the merge of the if (or the loop's own exit) that holds it.
    struct Item {
        uint32_t block = kNone;
        uint32_t body = kNone;   // loop: the list of its body; kNone for a block
        uint32_t follow = kNone;   // loop: where every exit goes; kNone when nothing leaves it
        // block: the list run for successors[block][i], or kNone.
        std::array<uint32_t, 2> arm = {kNone, kNone};
    };
    using List = std::vector<Item>;

    std::vector<List> lists;
    uint32_t root = kNone;
    uint32_t loops = 0, ifs = 0;
    // Why there is no root: an edge into the middle of a loop, a loop with exits to two different
    // places, or branches that cross.
    std::string reason;

    bool found() const { return root != kNone; }
};

// `successors` lists each block's distinct successors, taken first, as DispatchBlocks does. Block 0
// is the entry. Unreachable blocks are left out.
//
// Control stops in a block without successors. Two arms that both stop still get a common rest after
// them, so an emitter whose blocks cannot stop must give every such block one shared exit.
BlockStructure build_block_structure(std::span<const std::vector<uint32_t>> successors);

}   // namespace prosper::gpu::ir::cfg
