// block_structure_walk.hpp -- runs a BlockStructure as a program, to compare it with the graph.
#pragma once

#include "gpu/recompiler/ir/cfg/block_structure.hpp"

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace prosper::test {

using gpu::ir::cfg::BlockStructure;
using gpu::ir::cfg::kNone;

enum class Leaves : uint8_t { Next, Break, Continue, Stop };

template <class Choose>
struct StructureWalk {
    const BlockStructure& structure;
    std::span<const std::vector<uint32_t>> successors;
    Choose choose;
    size_t limit;
    std::vector<uint32_t> visited;

    static Leaves classify(uint32_t target, uint32_t header, uint32_t follow) {
        return target == header   ? Leaves::Continue
               : target == follow ? Leaves::Break
                                  : Leaves::Next;
    }
    Leaves list(uint32_t id, uint32_t header, uint32_t follow) {
        for (const auto& item : structure.lists[id]) {
            const Leaves leaves =
                item.body == kNone ? block(item, header, follow) : loop(item, header, follow);
            if (leaves != Leaves::Next) return leaves;
        }
        return Leaves::Next;
    }
    Leaves block(const BlockStructure::Item& item, uint32_t header, uint32_t follow) {
        if (visited.size() == limit) return Leaves::Stop;
        visited.push_back(item.block);
        const auto& edges = successors[item.block];
        if (edges.empty()) return Leaves::Stop;
        const size_t edge = edges.size() > 1 ? choose(item.block) : 0;
        const Leaves leaves = classify(edges[edge], header, follow);
        if (leaves != Leaves::Next || item.arm[edge] == kNone) return leaves;
        return list(item.arm[edge], header, follow);
    }
    Leaves loop(const BlockStructure::Item& item, uint32_t header, uint32_t follow) {
        while (true) {
            const Leaves leaves = list(item.body, item.block, item.follow);
            if (leaves == Leaves::Break) return classify(item.follow, header, follow);
            // Falling off a loop body is not a way out of it.
            if (leaves != Leaves::Continue) return Leaves::Stop;
        }
    }
};

// The blocks one execution visits: `choose(block)` picks the successor index at a block with two.
// Stops at a block without successors or after `limit` blocks. For comparing the structure with
// the graph; a structure that is wrong walks differently.
template <class Choose>
std::vector<uint32_t> walk_block_structure(const BlockStructure& structure,
                                           std::span<const std::vector<uint32_t>> successors,
                                           Choose choose, size_t limit) {
    StructureWalk<Choose> walk{structure, successors, choose, limit, {}};
    if (structure.found()) walk.list(structure.root, kNone, kNone);
    return std::move(walk.visited);
}

}   // namespace prosper::test
