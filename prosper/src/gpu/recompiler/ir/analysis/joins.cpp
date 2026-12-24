// joins.cpp -- see joins.hpp.
#include "gpu/recompiler/ir/analysis/joins.hpp"

#include <algorithm>

namespace prosper::gpu::ir::analysis {

namespace {

LaneSet named_at(const LaneSets& lanes, LaneSet set, uint32_t block) {
    return lanes.valid_at_entry(set, block) ? set : kNoLanes;
}

LaneSet wider(const LaneSets& lanes, LaneSet a, LaneSet b) {
    return lanes.within(a, b) ? b : a;
}

// CONFIDENCE: HIGH -- with E empty, "good in E" is vacuous, and W & ~P = E empty means W's lanes
// are P's. Each alternative is a true statement about this edge, so any one may be joined.
LaneSet join_empty_edge(const LaneSets& lanes, LaneSet joined, LaneSet good, LaneSet exec,
                        uint32_t block) {
    LaneSet best = lanes.meet(joined, named_at(lanes, good, block));
    best = wider(lanes, best, lanes.meet(joined, named_at(lanes, exec, block)));
    for (const LaneSets::Partition& split : lanes.partitions(exec))
        if (lanes.within(split.part, good))
            best = wider(lanes, best, lanes.meet(joined, named_at(lanes, split.whole, block)));
    return best;
}

// CONFIDENCE: HIGH -- where E is W on the way in, no lane has left the loop. On any other edge the
// lanes that have are lanes of that edge's W, so a word that is good in it is good in them.
// The first (widest) of the sets the word is good in, or null.
const LaneSets::LoopLeft* join_lanes_that_left(const LaneSets& lanes,
                                               std::span<const IncomingEdge> edges,
                                               const JoinTarget& target, size_t index,
                                               LaneSet WordFact::* threshold) {
    for (const LaneSets::LoopLeft& loop : lanes.left_loops(target.block))
        if (std::ranges::all_of(edges, [&](const IncomingEdge& edge) {
                const LaneSet whole = loop.whole_on(edge.from);
                const bool none_left = !edge.back && whole != kNoLanes && whole == edge.exec;
                return none_left ||
                       (whole != kNoLanes && lanes.within(whole, (*edge.facts)[index].*threshold));
            }))
            return &loop;
    return nullptr;
}

// CONFIDENCE: HIGH -- as for the block's EXEC: whichever edge was taken, the mask is that edge's.
LaneSet join_in_mask(const LaneSets& lanes, std::span<const IncomingEdge> edges,
                     const JoinTarget& target, size_t index, LaneSet WordFact::* threshold) {
    const auto good_in = [&](const IncomingEdge& edge, LaneSet mask) {
        const LaneSet good = (*edge.facts)[index].*threshold;
        if (lanes.within(mask, good)) return true;
        // EXEC is empty, and it and `part` are all of the mask.
        return edge.exec_empty &&
               std::ranges::any_of(lanes.partitions(edge.exec), [&](const auto& split) {
                   return lanes.within(split.part, good) && lanes.within(mask, split.whole);
               });
    };
    for (const JoinTarget::MaskPhi& mask : target.masks)
        if (std::ranges::all_of(edges, [&](const IncomingEdge& edge) {
                const auto here = mask.incoming.find(edge.from);
                return here != mask.incoming.end() && here->second != kNoLanes &&
                       good_in(edge, here->second);
            }))
            return mask.value;
    return kNoLanes;
}

LaneSet join_threshold(const LaneSets& lanes, std::span<const IncomingEdge> edges,
                       const JoinTarget& target, size_t index, LaneSet WordFact::* threshold) {
    LaneSet joined = kAllLanes;
    bool covers_exec = target.exec != kNoLanes;
    for (const IncomingEdge& edge : edges) {
        const LaneSet good = (*edge.facts)[index].*threshold;
        covers_exec = covers_exec &&
                      (edge.exec_empty || (edge.exec != kNoLanes && lanes.within(edge.exec, good)));
        if (!edge.exec_empty) joined = lanes.meet(joined, named_at(lanes, good, target.block));
    }
    for (const IncomingEdge& edge : edges)
        if (edge.exec_empty)
            joined = join_empty_edge(lanes, joined, (*edge.facts)[index].*threshold, edge.exec,
                                     target.block);
    // CONFIDENCE: HIGH -- whichever edge was taken, the block's EXEC is that edge's EXEC. At a
    // loop's header those lanes and the ones that left are all of W.
    const bool empty = std::ranges::all_of(edges, &IncomingEdge::exec_empty);
    if (covers_exec && !empty) {
        const auto* left = join_lanes_that_left(lanes, edges, target, index, threshold);
        if (left && !lanes.within(left->whole, joined)) return left->whole;
        if (!lanes.within(target.exec, joined)) return target.exec;
    }
    if (joined != kNoLanes && !(target.rewritten && (*target.rewritten)[index])) return joined;
    const auto* left = join_lanes_that_left(lanes, edges, target, index, threshold);
    if (left && !lanes.within(left->left, joined)) return left->left;
    if (joined != kNoLanes) return joined;
    const LaneSet mask = join_in_mask(lanes, edges, target, index, threshold);
    // EXEC is empty whichever edge was taken: true, but no other set is known by it.
    return mask == kNoLanes && covers_exec ? target.exec : mask;
}

}   // namespace

WordFact join_word(const LaneSets& lanes, std::span<const IncomingEdge> edges,
                   const JoinTarget& target, size_t index) {
    WordFact joined = (*edges.front().facts)[index];
    bool same = true, no_arbitrary = joined.defined_in == joined.no_hard_in;
    for (const IncomingEdge& edge : edges.subspan(1)) {
        const WordFact& fact = (*edge.facts)[index];
        same = same && fact.defined_in == joined.defined_in && fact.no_hard_in == joined.no_hard_in;
        no_arbitrary = no_arbitrary && fact.defined_in == fact.no_hard_in;
        joined.domain = join(joined.domain, fact.domain);
        joined.loaded = joined.loaded || fact.loaded;
    }
    // The common case by far: one fact on every edge, about every lane.
    if (same && joined.defined_in == kAllLanes) return joined;
    joined.defined_in = join_threshold(lanes, edges, target, index, &WordFact::defined_in);
    // One set for both thresholds on every edge is one question.
    joined.no_hard_in = no_arbitrary
                            ? joined.defined_in
                            : join_threshold(lanes, edges, target, index, &WordFact::no_hard_in);
    if (!lanes.within(joined.defined_in, joined.no_hard_in)) joined.no_hard_in = joined.defined_in;
    return joined;
}

}   // namespace prosper::gpu::ir::analysis
