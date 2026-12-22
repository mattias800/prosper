// lane_sets.cpp -- see lane_sets.hpp.
#include "gpu/recompiler/ir/analysis/lane_sets.hpp"

#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <algorithm>
#include <utility>

namespace prosper::gpu::ir::analysis {

using cfg::ExecValue;
using cfg::kNone;

const char* validity_name(Validity validity) {
    switch (validity) {
        case Validity::Defined: return "defined";
        case Validity::Arbitrary: return "arbitrary";
        case Validity::Hard: return "hard";
    }
    return "?";
}

LaneSets::LaneSets(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                   const cfg::ExecValues& values, uint32_t wave_size, bool entry_full,
                   bool recognize_full) {
    const size_t count = values.values.size();
    set_of_.resize(count);
    parent_.assign(count, kNoLanes);
    partition_.resize(count);
    block_.resize(count);
    if (recognize_full)
        mark_full(cfg, ins, values, wave_size, entry_full);
    else
        for (uint32_t id = 0; id < count; ++id) set_of_[id] = values.representative(id);
    for (uint32_t id = 0; id < count; ++id) {
        // The region's entry value has one instance: it is valid everywhere.
        const ExecValue& value = values.values[id];
        block_[id] = value.kind == ExecValue::Kind::Entry ? kNone : value.block;
        const uint32_t parent = id < values.subset_of.size() ? values.subset_of[id] : kNone;
        if (parent != kNone) parent_[id] = of(parent);
        if (const auto complement = values.complement(id); complement.present())
            partition_[id] = {of(complement.whole), of(complement.part)};
    }
    number_dominators(cfg);
}

// set_of_: the representative of each value, or kAllLanes when it enables every lane. A phi is
// full when every incoming value is, a greatest fixpoint over the phis.
void LaneSets::mark_full(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                         const cfg::ExecValues& values, uint32_t wave_size, bool entry_full) {
    const uint32_t count = static_cast<uint32_t>(values.values.size());
    std::vector<bool> full(count, true);
    const auto full_value = [&](uint32_t id) {
        return id < count && full[values.representative(id)];
    };
    const auto is_exec_phi = [&](const ExecValue& value) {
        return (value.kind == ExecValue::Kind::Phi ||
                value.kind == ExecValue::Kind::DispatchReload) &&
               value.location == cfg::kExecLocation && value.same_as == kNone &&
               value.block < cfg.blocks.size();
    };
    const auto evaluate = [&](uint32_t id) {
        const ExecValue& value = values.values[id];
        if (value.kind == ExecValue::Kind::Entry)
            return entry_full && value.location == cfg::kExecLocation;
        if (value.kind == ExecValue::Kind::Write)
            return value.location == cfg::kExecLocation && value.inst < ins.size() &&
                   vector_exec_is_full_after_write(
                       ins[value.inst], full_value(values.exec_before[value.inst]), wave_size);
        if (!is_exec_phi(value)) return false;
        bool all = value.block != 0 || entry_full;
        for (uint32_t pred : cfg.preds[value.block])
            if (cfg.reachable[pred])
                all = all && full_value(values.exec_after[cfg.blocks[pred].last]);
        return all;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t id = 0; id < count; ++id)
            if (full[id] && values.values[id].same_as == kNone && !evaluate(id)) {
                full[id] = false;
                changed = true;
            }
    }
    for (uint32_t id = 0; id < count; ++id) {
        const uint32_t name = values.representative(id);
        set_of_[id] = full[name] ? kAllLanes : name;
    }
}

void LaneSets::number_dominators(const cfg::GuestCfg& cfg) {
    const uint32_t count = static_cast<uint32_t>(cfg.blocks.size());
    dom_in_.assign(count, 0);
    dom_out_.assign(count, 0);
    std::vector<std::vector<uint32_t>> children(count);
    for (uint32_t block = 1; block < count; ++block)
        if (cfg.idom[block] != kNone) children[cfg.idom[block]].push_back(block);
    if (!count) return;
    uint32_t clock = 0;
    std::vector<std::pair<uint32_t, size_t>> stack{{0, 0}};
    dom_in_[0] = ++clock;
    while (!stack.empty()) {
        auto& [block, next] = stack.back();
        if (next == children[block].size()) {
            dom_out_[block] = ++clock;
            stack.pop_back();
            continue;
        }
        const uint32_t child = children[block][next++];
        dom_in_[child] = ++clock;
        stack.emplace_back(child, 0);
    }
}

LaneSet LaneSets::of(uint32_t exec_value) const {
    return exec_value < set_of_.size() ? set_of_[exec_value] : kNoLanes;
}

bool LaneSets::within(LaneSet inner, LaneSet outer) const {
    if (inner == outer || inner == kNoLanes || outer == kAllLanes) return true;
    if (outer == kNoLanes || inner == kAllLanes) return false;
    // The relation is acyclic by construction; the bound only keeps a defect from hanging.
    for (size_t hop = 0; hop < parent_.size() && inner < parent_.size(); ++hop) {
        inner = parent_[inner];
        if (inner == outer) return true;
    }
    return false;
}

LaneSet LaneSets::meet(LaneSet a, LaneSet b) const {
    if (within(a, b)) return a;
    return within(b, a) ? b : kNoLanes;
}

WordFact LaneSets::join(const WordFact& a, const WordFact& b) const {
    return {meet(a.defined_in, b.defined_in), meet(a.no_hard_in, b.no_hard_in),
            analysis::join(a.domain, b.domain), a.loaded || b.loaded};
}

LaneSets::Partition LaneSets::partition(LaneSet exec) const {
    return exec < partition_.size() ? partition_[exec] : Partition{};
}

LaneSet LaneSets::unite(LaneSet old, LaneSet exec) const {
    if (within(exec, old)) return old;
    const Partition split = partition(exec);
    if (split.part != kNoLanes && within(split.part, old)) return split.whole;
    return exec;
}

bool LaneSets::valid_at_entry(LaneSet set, uint32_t block) const {
    if (set == kNoLanes || set == kAllLanes) return true;
    const uint32_t definition = set < block_.size() ? block_[set] : kNone;
    if (definition == kNone) return true;
    return definition != block && definition < dom_in_.size() && dom_in_[definition] &&
           dom_in_[definition] < dom_in_[block] && dom_out_[block] < dom_out_[definition];
}

Validity LaneSets::validity(const WordFact& fact, LaneSet exec) const {
    // No EXEC value known: only a fact about every lane answers.
    if (exec == kNoLanes) exec = kAllLanes;
    if (within(exec, fact.defined_in)) return Validity::Defined;
    return within(exec, fact.no_hard_in) ? Validity::Arbitrary : Validity::Hard;
}

}   // namespace prosper::gpu::ir::analysis
