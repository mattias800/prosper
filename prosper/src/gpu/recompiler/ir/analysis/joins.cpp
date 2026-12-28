// joins.cpp -- see joins.hpp.
#include "gpu/recompiler/ir/analysis/joins.hpp"

#include <algorithm>

namespace prosper::gpu::ir::analysis {

namespace {

// CONFIDENCE: HIGH -- where E is W on the way in, no lane has left the loop. On any other edge the
// lanes that have are lanes of that edge's W, so a word that is good in it is good in them.
// Or, where a pass takes P out of the header's EXEC and nothing else (that edge's EXEC is H & ~P), the
// lanes that have left then are the ones that had before the pass, and P.
// The first (widest) of the sets the word is good in, or null.
const LaneSets::LoopLeft* join_lanes_that_left(const LaneSets& lanes,
                                               std::span<const IncomingEdge> edges,
                                               const JoinTarget& target, size_t index,
                                               LaneSet WordFact::* threshold) {
    for (const LaneSets::LoopLeft& loop : lanes.left_loops(target.block))
        if (std::ranges::all_of(edges, [&](const IncomingEdge& edge) {
                const LaneSet whole = loop.whole_on(edge.from);
                const bool none_left = !edge.back && whole != kNoLanes && whole == edge.exec;
                if (none_left) return true;
                const LaneSet good = (*edge.facts)[index].*threshold;
                if (whole == kNoLanes) return false;
                if (lanes.within(whole, good)) return true;
                return edge.back && whole == loop.whole && lanes.within(loop.left, good) &&
                       std::ranges::any_of(lanes.partitions(edge.exec), [&](const auto& split) {
                           return split.whole == target.exec && lanes.within(split.part, good);
                       });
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
    bool several = false;   // what is left of a union can be less than another set below
    for (const IncomingEdge& edge : edges) {
        LaneSet good = (*edge.facts)[index].*threshold;
        several = several || lanes.members(good).size() > 1;
        covers_exec = covers_exec &&
                      (edge.exec_empty || (edge.exec != kNoLanes && lanes.within(edge.exec, good)));
        // CONFIDENCE: HIGH -- with E empty, "good in E" is vacuous, and W & ~P = E empty means W's
        // lanes are P's: what a write under E would make good is good already.
        if (edge.exec_empty) good = lanes.unite(good, edge.exec);
        joined = lanes.meet(joined, lanes.named_at(good, target.block));
    }
    if (joined == kAllLanes) return joined;
    // CONFIDENCE: HIGH -- whichever edge was taken, the block's EXEC is that edge's EXEC. At a
    // loop's header those lanes and the ones that left are all of W.
    const bool empty = std::ranges::all_of(edges, &IncomingEdge::exec_empty);
    if (covers_exec && !empty) {
        const auto* left = join_lanes_that_left(lanes, edges, target, index, threshold);
        if (left && !lanes.within(left->whole, joined)) return lanes.unite(left->whole, joined);
        if (!lanes.within(target.exec, joined)) return lanes.unite(joined, target.exec);
    }
    several = several || lanes.members(joined).size() > 1;
    if (joined != kNoLanes && !several && !(target.rewritten && (*target.rewritten)[index]))
        return joined;
    const auto* left = join_lanes_that_left(lanes, edges, target, index, threshold);
    if (left && !lanes.within(left->left, joined)) return lanes.unite(joined, left->left);
    if (joined != kNoLanes && !several) return joined;
    const LaneSet mask = join_in_mask(lanes, edges, target, index, threshold);
    // EXEC is empty whichever edge was taken: true, but no other set is known by it.
    if (mask == kNoLanes && joined == kNoLanes) return covers_exec ? target.exec : mask;
    return mask == kNoLanes ? joined : lanes.unite(joined, mask);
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
