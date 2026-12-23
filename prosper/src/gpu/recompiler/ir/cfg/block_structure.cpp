// block_structure.cpp -- see block_structure.hpp.
//
// Natural loops first, inner before outer: each loop's blocks reduce to one node with one way out.
// Reducing an acyclic graph applies three rules until one node is left: append a node to its only
// predecessor, and fold one or two single-entry arms into the branch above them. A graph on which
// no rule applies has crossing branches.
#include "gpu/recompiler/ir/cfg/block_structure.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace prosper::gpu::ir::cfg {
namespace {

// A reduced part of the graph: what to run, and the distinct blocks control can go to afterwards.
// Two of them only when the list ends in a conditional block whose arms are not folded yet.
struct Node {
    BlockStructure::List items;
    std::vector<uint32_t> succ;
};
using Nodes = std::map<uint32_t, Node>;   // by entry block

class Builder {
public:
    explicit Builder(std::span<const std::vector<uint32_t>> successors) : graph_(successors) {}

    BlockStructure build() {
        if (graph_.empty()) {
            out_.reason = "empty graph";
            return std::move(out_);
        }
        order_blocks();
        find_dominators();
        Nodes nodes;
        for (uint32_t block : order_)
            nodes[block] = {{BlockStructure::Item{.block = block}}, graph_[block]};
        if (collapse_loops(nodes) && reduce(nodes, 0, "branches cross"))
            out_.root = store(std::move(nodes.at(0).items));
        return std::move(out_);
    }

private:
    bool fail(const char* why, uint32_t block) {
        out_.reason = std::string(why) + " at block " + std::to_string(block);
        return false;
    }

    uint32_t store(BlockStructure::List list) {
        out_.lists.push_back(std::move(list));
        return static_cast<uint32_t>(out_.lists.size() - 1);
    }

    // Reverse post-order from the entry, and each block's position in it.
    void order_blocks() {
        position_.assign(graph_.size(), kNone);
        std::vector<bool> seen(graph_.size(), false);
        std::vector<std::pair<uint32_t, size_t>> stack{{0, 0}};
        seen[0] = true;
        while (!stack.empty()) {
            auto& [block, next] = stack.back();
            if (next == graph_[block].size()) {
                order_.push_back(block);
                stack.pop_back();
                continue;
            }
            const uint32_t target = graph_[block][next++];
            if (!seen[target]) {
                seen[target] = true;
                stack.push_back({target, 0});
            }
        }
        std::reverse(order_.begin(), order_.end());
        for (uint32_t i = 0; i < order_.size(); ++i) position_[order_[i]] = i;
        preds_.resize(graph_.size());
        for (uint32_t block : order_)
            for (uint32_t target : graph_[block]) preds_[target].push_back(block);
    }

    void find_dominators() {
        idom_.assign(graph_.size(), kNone);
        idom_[0] = 0;
        const auto common = [&](uint32_t a, uint32_t b) {
            while (a != b) {
                while (position_[a] > position_[b]) a = idom_[a];
                while (position_[b] > position_[a]) b = idom_[b];
            }
            return a;
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (uint32_t block : order_) {
                if (!block) continue;
                uint32_t dominator = kNone;
                for (uint32_t pred : preds_[block])
                    if (idom_[pred] != kNone)
                        dominator = dominator == kNone ? pred : common(dominator, pred);
                changed |= idom_[block] != dominator;
                idom_[block] = dominator;
            }
        }
    }

    bool dominates(uint32_t a, uint32_t b) const {
        while (position_[b] > position_[a]) b = idom_[b];
        return a == b;
    }

    // Header -> the blocks of its natural loop. False when a loop has a second entry.
    bool find_loops(std::map<uint32_t, std::set<uint32_t>>& loops) {
        for (uint32_t latch : order_)
            for (uint32_t header : graph_[latch]) {
                if (position_[header] > position_[latch]) continue;
                if (!dominates(header, latch))
                    return fail("a branch enters the middle of a loop", header);
                auto& blocks = loops[header];
                blocks.insert(header);
                std::vector<uint32_t> work{latch};
                while (!work.empty()) {
                    const uint32_t block = work.back();
                    work.pop_back();
                    if (!blocks.insert(block).second) continue;
                    work.insert(work.end(), preds_[block].begin(), preds_[block].end());
                }
            }
        return true;
    }

    bool collapse_loops(Nodes& nodes) {
        std::map<uint32_t, std::set<uint32_t>> loops;
        if (!find_loops(loops)) return false;
        // Later headers first. That is inner before outer, and it also reduces a loop that sits on
        // the way out of another one before the other one takes that path in.
        std::vector<uint32_t> headers;
        headers.reserve(loops.size());
        for (const auto& [header, blocks] : loops) headers.push_back(header);
        std::sort(headers.begin(), headers.end(),
                  [&](uint32_t a, uint32_t b) { return position_[a] > position_[b]; });
        for (uint32_t header : headers)
            if (!collapse_loop(nodes, header, loops[header])) return false;
        return true;
    }

    bool collapse_loop(Nodes& nodes, uint32_t header, const std::set<uint32_t>& blocks) {
        Nodes body;
        std::set<uint32_t> exits;
        for (uint32_t block : blocks)
            if (const auto node = nodes.find(block); node != nodes.end())
                for (uint32_t target : node->second.succ)
                    if (!blocks.contains(target)) exits.insert(target);
        uint32_t follow = kNone;
        for (uint32_t exit : exits)
            if (follow == kNone || position_[exit] > position_[follow]) follow = exit;
        std::set<uint32_t> members = blocks;
        for (uint32_t exit : exits)
            if (exit != follow && !members.contains(exit) &&
                !add_exit_path(nodes, exit, follow, members))
                return fail("a loop has exits to two places", header);
        for (uint32_t block : members)
            if (auto node = nodes.extract(block)) body.insert(std::move(node));
        for (auto& [block, node] : body)
            std::erase_if(node.succ, [&](uint32_t t) { return t == header || t == follow; });
        if (!reduce(body, header, "branches cross in a loop")) return false;
        BlockStructure::Item loop{.block = header, .follow = follow};
        loop.body = store(std::move(body.at(header).items));
        nodes[header] = {{loop}, {}};
        if (follow != kNone) nodes[header].succ.push_back(follow);
        ++out_.loops;
        return true;
    }

    // Code that only a loop's exit reaches and that then joins the other exits belongs to the loop:
    // it runs before the break. Adds the nodes from `exit` up to `follow` to `members`.
    bool add_exit_path(const Nodes& nodes, uint32_t exit, uint32_t follow,
                       std::set<uint32_t>& members) const {
        std::set<uint32_t> path;
        std::vector<uint32_t> work{exit};
        while (!work.empty()) {
            const uint32_t block = work.back();
            work.pop_back();
            if (block == follow || path.contains(block)) continue;
            if (members.contains(block) || !nodes.contains(block)) return false;
            path.insert(block);
            const auto& succ = nodes.at(block).succ;
            work.insert(work.end(), succ.begin(), succ.end());
        }
        for (const auto& [from, node] : nodes)
            for (uint32_t target : node.succ)
                if (path.contains(target) && !path.contains(from) && !members.contains(from))
                    return false;
        members.insert(path.begin(), path.end());
        return true;
    }

    static std::map<uint32_t, uint32_t> count_preds(const Nodes& nodes) {
        std::map<uint32_t, uint32_t> count;
        for (const auto& [block, node] : nodes)
            for (uint32_t target : node.succ) ++count[target];
        return count;
    }

    // Reduces an acyclic set of nodes to the one at `entry`.
    bool reduce(Nodes& nodes, uint32_t entry, const char* why) {
        while (nodes.size() > 1) {
            const auto preds = count_preds(nodes);
            const bool reduced = std::any_of(nodes.begin(), nodes.end(), [&](auto& at) {
                return append(nodes, at.second, preds) || fold_arms(nodes, at.second, preds);
            });
            if (!reduced) return fail(why, entry);
        }
        return true;
    }

    static bool append(Nodes& nodes, Node& node, const std::map<uint32_t, uint32_t>& preds) {
        if (node.succ.size() != 1 || preds.at(node.succ[0]) != 1) return false;
        Node next = std::move(nodes.extract(node.succ[0]).mapped());
        node.items.insert(node.items.end(), next.items.begin(), next.items.end());
        node.succ = std::move(next.succ);
        return true;
    }

    bool fold_arms(Nodes& nodes, Node& node, const std::map<uint32_t, uint32_t>& preds) {
        if (node.succ.size() != 2) return false;
        // Every place control can be after the arms that can be folded have run.
        const auto after = [&](bool first, bool second) {
            std::set<uint32_t> out;
            for (size_t i = 0; i < 2; ++i) {
                if (!(i ? second : first)) {
                    out.insert(node.succ[i]);
                    continue;
                }
                const auto& succ = nodes.at(node.succ[i]).succ;
                out.insert(succ.begin(), succ.end());
            }
            return out;
        };
        const bool first = preds.at(node.succ[0]) == 1, second = preds.at(node.succ[1]) == 1;
        for (const auto [a, c] : {std::pair{first, false}, {false, second}, {first, second}}) {
            if (!a && !c) continue;
            const std::set<uint32_t> out = after(a, c);
            if (out.size() > 1) continue;
            const std::vector<uint32_t> targets = node.succ;
            if (a) take_arm(nodes, node, targets[0]);
            if (c) take_arm(nodes, node, targets[1]);
            node.succ.assign(out.begin(), out.end());
            ++out_.ifs;
            return true;
        }
        return false;
    }

    void take_arm(Nodes& nodes, Node& node, uint32_t target) {
        BlockStructure::Item& branch = node.items.back();
        const auto& edges = graph_[branch.block];
        const size_t edge = std::find(edges.begin(), edges.end(), target) - edges.begin();
        branch.arm.at(edge) = store(std::move(nodes.extract(target).mapped().items));
    }

    std::span<const std::vector<uint32_t>> graph_;
    std::vector<uint32_t> order_, position_, idom_;
    std::vector<std::vector<uint32_t>> preds_;
    BlockStructure out_;
};

}   // namespace

BlockStructure build_block_structure(std::span<const std::vector<uint32_t>> successors) {
    return Builder(successors).build();
}

}   // namespace prosper::gpu::ir::cfg
