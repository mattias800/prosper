#include "gpu/recompiler/spirv_fragment_lane_selection.hpp"

#include <algorithm>
#include <optional>

namespace prosper::gpu {
namespace {
constexpr uint32_t kExtract = 81, kCopy = 83, kSelect = 169, kOr = 166, kAnd = 167, kNot = 168,
                   kPhi = 245;

// A value under the assumptions: a known word, or "the same value as this id".
struct Known {
    bool constant = false;
    uint32_t value = 0; // the literal, or the representative id
    bool operator==(const Known&) const = default;
};

class LaneView {
public:
    explicit LaneView(const FragmentLaneGraph& graph) : graph_(graph) {}

    // False when it contradicts an earlier assumption: no lane is in this state.
    bool assume(uint32_t id, bool truth) {
        std::vector<std::pair<uint32_t, bool>> pending{{id, truth}};
        while (!pending.empty()) {
            const auto [current, value] = pending.back();
            pending.pop_back();
            const auto found = graph_.values.find(current);
            if (found == graph_.values.end() || !found->second.boolean) continue;
            const auto& definition = found->second;
            if (definition.constant && (definition.literal != 0) != value) return false;
            const auto [fact, inserted] = facts_.emplace(current, value);
            if (!inserted) {
                if (fact->second != value) return false;
                continue;
            }
            const auto& in = definition.operands;
            if (definition.opcode == kCopy && in.size() == 1) pending.emplace_back(in[0], value);
            if (definition.opcode == kNot && in.size() == 1) pending.emplace_back(in[0], !value);
            // A TRUE And (FALSE Or) fixes both operands; the other outcome fixes one only when the
            // other is the operation's identity constant.
            if ((definition.opcode == kAnd || definition.opcode == kOr) && in.size() == 2) {
                const bool identity = definition.opcode == kAnd;
                for (size_t n : {size_t{0}, size_t{1}})
                    if (value == identity || is_constant(in[1 - n], identity))
                        pending.emplace_back(in[n], value);
            }
            if (definition.opcode == kSelect && in.size() == 3 && is_constant(in[2], false) &&
                value) {
                pending.emplace_back(in[0], true);
                pending.emplace_back(in[1], true);
            }
        }
        memo_.clear();
        return true;
    }

    Known resolve(uint32_t id) {
        if (const auto fact = facts_.find(id); fact != facts_.end())
            return {true, fact->second ? 1u : 0u};
        if (const auto known = memo_.find(id); known != memo_.end()) return known->second;
        const Known self{false, id};
        const auto found = graph_.values.find(id);
        if (found == graph_.values.end()) return self;
        const auto& value = found->second;
        if (value.constant && value.word) return memo_[id] = {true, value.literal};
        // Only Boolean/Int32 values are forwarded: a float Select or Copy may quiet a NaN.
        if (!value.word) return memo_[id] = self;
        memo_[id] = self;   // an incomplete chain can only lose precision
        return memo_[id] = evaluate(value).value_or(self);
    }

    // Whether this lane may branch on `id`. `seeds` are already known to be defined in it. Only a
    // Select masks an undefined operand away; `false AND undefined` does not.
    bool defined(uint32_t id, const std::unordered_set<uint32_t>& seeds) {
        std::unordered_set<uint32_t> seen;
        std::vector<uint32_t> pending{id};
        while (!pending.empty()) {
            const uint32_t current = pending.back();
            pending.pop_back();
            if (seeds.contains(current) || !seen.insert(current).second) continue;
            const auto found = graph_.values.find(current);
            if (found == graph_.values.end()) return false;
            if (found->second.constant) continue;
            if (!found->second.total || found->second.operands.empty()) return false;
            const auto& in = found->second.operands;
            if (found->second.opcode == kSelect && in.size() == 3) {
                pending.push_back(in[0]);
                const Known condition = resolve(in[0]);
                if (!condition.constant || condition.value) pending.push_back(in[1]);
                if (!condition.constant || !condition.value) pending.push_back(in[2]);
            } else {
                pending.insert(pending.end(), in.begin(), in.end());
            }
        }
        return true;
    }

    // Whether `id` reaches its resolved value without an undefined operand on the way. The leaf it
    // ends at needs no proof: the caller has shown the other side publishes that same leaf.
    bool resolves_cleanly(uint32_t id, const std::unordered_set<uint32_t>& seeds) {
        std::unordered_set<uint32_t> seen;
        std::vector<uint32_t> pending{id};
        while (!pending.empty()) {
            const uint32_t current = pending.back();
            pending.pop_back();
            // Its own representative: this is the leaf.
            if (!seen.insert(current).second || resolve(current) == Known{false, current}) continue;
            const auto found = graph_.values.find(current);
            if (found == graph_.values.end()) continue;
            const auto& in = found->second.operands;
            const uint32_t op = found->second.opcode;
            if (op == kCopy || op == kPhi) {
                pending.insert(pending.end(), in.begin(), in.end());
            } else if (op == kSelect && in.size() == 3) {
                if (!defined(in[0], seeds)) return false;
                const Known condition = resolve(in[0]);
                if (!condition.constant || condition.value) pending.push_back(in[1]);
                if (!condition.constant || !condition.value) pending.push_back(in[2]);
            } else if ((op == kAnd || op == kOr || op == kNot) && !defined(current, seeds)) {
                return false;
            }
        }
        return true;
    }

    bool is_constant(uint32_t id, bool truth) const {
        const auto found = graph_.values.find(id);
        return found != graph_.values.end() && found->second.constant && found->second.boolean &&
               (found->second.literal != 0) == truth;
    }

private:
    std::optional<Known> evaluate(const FragmentLaneValue& value) {
        const auto& in = value.operands;
        const Known yes{true, 1}, no{true, 0};
        if (value.opcode == kCopy && in.size() == 1) return resolve(in[0]);
        if (value.opcode == kSelect && in.size() == 3) {
            const Known condition = resolve(in[0]), a = resolve(in[1]), b = resolve(in[2]);
            if (condition.constant) return condition.value ? a : b;
            if (a == b) return a;
        }
        if (value.opcode == kNot && in.size() == 1) {
            const Known a = resolve(in[0]);
            if (a.constant) return a.value ? no : yes;
        }
        if ((value.opcode == kAnd || value.opcode == kOr) && in.size() == 2) {
            const Known a = resolve(in[0]), b = resolve(in[1]);
            const Known absorbing = value.opcode == kAnd ? no : yes;
            if (a == absorbing || b == absorbing) return absorbing;
            if (a.constant) return b;
            if (b.constant || a == b) return a;
        }
        if (value.opcode == kPhi && !in.empty()) {
            const Known first = resolve(in[0]);
            if (std::all_of(in.begin() + 1, in.end(),
                            [&](uint32_t id) { return resolve(id) == first; }))
                return first;
        }
        return std::nullopt;
    }

    const FragmentLaneGraph& graph_;
    std::unordered_map<uint32_t, bool> facts_;
    std::unordered_map<uint32_t, Known> memo_;
};

struct Region {
    std::unordered_set<uint32_t> when_true, when_false;
    bool reads = false;
};

// Blocks reachable from `start` before `merge`; empty optional when one may not become per-lane.
std::optional<std::unordered_set<uint32_t>> arm(const FragmentLaneGraph& graph, uint32_t start,
                                                uint32_t header, uint32_t merge) {
    std::unordered_set<uint32_t> blocks;
    std::vector<uint32_t> pending{start};
    while (!pending.empty()) {
        const uint32_t block = pending.back();
        pending.pop_back();
        if (block == merge || !blocks.insert(block).second) continue;
        const auto found = graph.blocks.find(block);
        if (block == header || found == graph.blocks.end() || !found->second.per_lane ||
            found->second.successors.empty())
            return std::nullopt;
        pending.insert(pending.end(), found->second.successors.begin(),
                       found->second.successors.end());
    }
    return blocks;
}

std::optional<Region> selection_region(const FragmentLaneGraph& graph,
                                       const FragmentLaneVote& vote) {
    const auto header = graph.blocks.find(vote.block);
    if (header == graph.blocks.end() || !vote.only_controls_its_block ||
        header->second.condition != vote.id || !header->second.merge ||
        header->second.successors.size() != 2)
        return std::nullopt;
    const uint32_t merge = header->second.merge;
    auto when_true = arm(graph, header->second.successors[0], vote.block, merge);
    auto when_false = arm(graph, header->second.successors[1], vote.block, merge);
    if (!when_true || !when_false || !graph.blocks.contains(merge)) return std::nullopt;
    // Single entry: control reaches the region and its merge only through this header.
    for (const auto& [id, block] : graph.blocks) {
        if (id == vote.block || when_true->contains(id) || when_false->contains(id)) continue;
        for (uint32_t next : block.successors)
            if (next == merge || when_true->contains(next) || when_false->contains(next))
                return std::nullopt;
        // Only a merge Phi may publish a value of the region. A valid module guarantees it.
        for (uint32_t use : block.uses)
            if (const auto value = graph.values.find(use);
                value != graph.values.end() && (when_true->contains(value->second.block) ||
                                                when_false->contains(value->second.block)))
                return std::nullopt;
    }
    for (uint32_t id : *when_true)
        if (when_false->contains(id)) return std::nullopt;
    const auto reads = [&](uint32_t id) { return graph.blocks.at(id).reads; };
    const bool any_reads = std::any_of(when_true->begin(), when_true->end(), reads) ||
                           std::any_of(when_false->begin(), when_false->end(), reads);
    return Region{std::move(*when_true), std::move(*when_false), any_reads};
}

// Every lane that reaches a vote evaluated its predicate, so what the predicate strictly depends on
// is defined there. A Select vouches for its condition only, an extract for its component but not
// for the rest of the vector, a Phi for nothing.
std::unordered_set<uint32_t> defined_by(const FragmentLaneGraph& graph, uint32_t predicate) {
    std::unordered_set<uint32_t> defined = graph.uniform;
    std::unordered_set<uint32_t> seen;
    std::vector<uint32_t> pending{predicate};
    while (!pending.empty()) {
        const uint32_t id = pending.back();
        pending.pop_back();
        if (!seen.insert(id).second) continue;
        defined.insert(id);
        const auto found = graph.values.find(id);
        if (found == graph.values.end() || !found->second.total || found->second.opcode == kPhi ||
            found->second.opcode == kExtract)
            continue;
        const auto& in = found->second.operands;
        if (found->second.opcode == kSelect)
            pending.push_back(in.front());
        else
            pending.insert(pending.end(), in.begin(), in.end());
    }
    return defined;
}

// The conjuncts of a predicate that are not uniform: `mask AND u` leaves `mask`.
uint32_t varying_part(const FragmentLaneGraph& graph, const LaneView& view, uint32_t predicate) {
    for (std::unordered_set<uint32_t> seen; seen.insert(predicate).second;) {
        const auto found = graph.values.find(predicate);
        if (found == graph.values.end()) break;
        const auto& in = found->second.operands;
        const bool both = found->second.opcode == kAnd && in.size() == 2;
        const bool masked =
            found->second.opcode == kSelect && in.size() == 3 && view.is_constant(in[2], false);
        if (!both && !masked) break;
        if (graph.uniform.contains(in[1]))
            predicate = in[0];
        else if (graph.uniform.contains(in[0]))
            predicate = in[1];
    }
    return predicate;
}
}   // namespace

std::unordered_set<uint32_t> prove_fragment_lane_selections(const FragmentLaneGraph& graph) {
    std::unordered_set<uint32_t> proved;
    if (graph.has_loop) return proved;
    std::unordered_map<uint32_t, Region> regions;
    for (const auto& vote : graph.votes)
        if (auto region = selection_region(graph, vote))
            regions.emplace(vote.id, std::move(*region));

    const auto certified = [&](const FragmentLaneVote& vote) {
        const auto& region = regions.at(vote.id);
        LaneView view(graph);
        for (const auto& outer : graph.votes)
            if (proved.contains(outer.id) && regions.at(outer.id).when_true.contains(vote.block) &&
                !view.assume(outer.predicate, true))
                return true;   // no lane reaches this block
        if (!view.assume(varying_part(graph, view, vote.predicate), false)) return true;
        // From here some lane may move to the FALSE side, where it would run a new read.
        if (region.reads && !region.when_false.empty()) return false;
        // The FALSE side gains lanes, so each branch in it needs a defined condition there, and what
        // it publishes must not depend on an undefined value. For a one-arm skip that side is the
        // header's own edge. The TRUE side only loses lanes.
        const auto seeds = defined_by(graph, vote.predicate);
        for (uint32_t id : region.when_false)
            if (const auto& block = graph.blocks.at(id);
                block.successors.size() > 1 &&
                (!block.condition || !view.defined(block.condition, seeds)))
                return false;
        const auto& phis = graph.blocks.at(graph.blocks.at(vote.block).merge).phis;
        return std::all_of(phis.begin(), phis.end(), [&](uint32_t id) {
            if (!graph.live.contains(id)) return true;
            const auto& in = graph.values.at(id).operands;
            const auto& from = graph.values.at(id).phi_predecessors;
            if (in.empty() || from.size() != in.size()) return false;
            for (size_t n = 0; n < in.size(); ++n)
                if (view.resolve(in[n]) != view.resolve(in.front()) ||
                    (!region.when_true.contains(from[n]) && !view.resolves_cleanly(in[n], seeds)))
                    return false;
            return true;
        });
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto& vote : graph.votes)
            if (regions.contains(vote.id) && !proved.contains(vote.id) && certified(vote))
                changed = proved.insert(vote.id).second;
    }
    return proved;
}

}   // namespace prosper::gpu
