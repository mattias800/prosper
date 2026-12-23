// branch_conditions.cpp -- see branch_conditions.hpp.
#include "gpu/recompiler/ir/analysis/branch_conditions.hpp"

#include <algorithm>

namespace prosper::gpu::ir::analysis {
namespace {

WordId condition_word(cfg::Terminator term) {
    switch (term) {
        case cfg::Terminator::CondScc0:
        case cfg::Terminator::CondScc1: return kSccWord;
        case cfg::Terminator::CondVccz:
        case cfg::Terminator::CondVccnz: return kVccWord;
        case cfg::Terminator::CondExecz:
        case cfg::Terminator::CondExecnz: return kExecWord;
        default: return kNoWord;
    }
}

// The set EXEC enabled where a branch on it led to `block` and to nowhere else because a lane is
// on: some lane is in that set from here on. kNoLanes for any other way in.
LaneSet nonempty_on_entry(const cfg::GuestCfg& cfg, const WordFacts& facts, uint32_t block) {
    const auto& preds = cfg.preds[block];
    if (preds.size() != 1 || !cfg.reachable[preds.front()]) return kNoLanes;
    const cfg::GuestBlock& from = cfg.blocks[preds.front()];
    const bool execz = from.term == cfg::Terminator::CondExecz;
    if (!execz && from.term != cfg::Terminator::CondExecnz) return kNoLanes;
    return from.succ[!execz] == block && from.succ[execz] != block ? facts.exec_before(from.last)
                                                                   : kNoLanes;
}

// A scalar's fact reads "whenever this set is not empty" (AGENTS.md), so it holds outright below a
// branch that proves a lane of the set on. CONFIDENCE: HIGH -- the EXEC value is defined above that
// branch, which dominates `block`, so its name means the same instance in both places.
bool holds_outright(const cfg::GuestCfg& cfg, const WordFacts& facts, uint32_t block, LaneSet set) {
    if (set == kNoLanes) return false;
    for (uint32_t at = block;; at = cfg.idom[at]) {
        const LaneSet on = nonempty_on_entry(cfg, facts, at);
        if (on != kNoLanes && facts.lanes().within(on, set)) return true;
        if (cfg.idom[at] == at) return false;
    }
}

}   // namespace

std::vector<BranchCondition> branch_conditions(const cfg::GuestCfg& cfg,
                                               std::span<const Rdna2Inst> ins,
                                               const WordFacts& facts, uint32_t wave_size) {
    std::vector<BranchCondition> conditions;
    for (uint32_t block = 0; block < cfg.blocks.size(); ++block) {
        const cfg::GuestBlock& b = cfg.blocks[block];
        const WordId word = condition_word(b.term);
        if (word == kNoWord || !facts.facts_at_entry(block)) continue;
        const FactState state = facts.facts_at(block, b.last);
        const auto validity = [&](WordId of) {
            const WordFact fact = facts.fact(state, of);
            const Validity all = facts.lanes().validity(fact, kAllLanes);
            if (word == kExecWord || all == Validity::Defined) return all;
            if (holds_outright(cfg, facts, block, fact.defined_in)) return Validity::Defined;
            return holds_outright(cfg, facts, block, fact.no_hard_in) ? Validity::Arbitrary : all;
        };
        BranchCondition condition{b.last, ins[b.last].pc, word, validity(word)};
        if (word == kVccWord && wave_size == 64)
            condition.validity = std::max(condition.validity, validity(kVccWord + 1));
        conditions.push_back(condition);
    }
    return conditions;
}

}   // namespace prosper::gpu::ir::analysis
