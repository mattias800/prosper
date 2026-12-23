// lane_sets.cpp -- see lane_sets.hpp.
#include "gpu/recompiler/ir/analysis/lane_sets.hpp"

#include "gpu/recompiler/ir/analysis/state_words.hpp"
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
                   const cfg::ExecValues& values, const Options& options) {
    const size_t count = values.values.size();
    set_of_.resize(count);
    parent_.assign(count, kNoLanes);
    whole_quads_.resize(count);
    partition_.resize(count);
    block_.resize(count);
    find_full(cfg, ins, values, options.wave_size, options.entry_full);
    for (uint32_t id = 0; id < count; ++id) {
        const uint32_t name = values.representative(id);
        set_of_[id] = options.recognize_full && full_[name] ? kAllLanes : name;
    }
    for (uint32_t id = 0; id < count; ++id) {
        // The region's entry value has one instance: it is valid everywhere.
        const ExecValue& value = values.values[id];
        block_[id] = value.kind == ExecValue::Kind::Entry ? kNone : value.block;
        const uint32_t parent = id < values.subset_of.size() ? values.subset_of[id] : kNone;
        if (parent != kNone) parent_[id] = of(parent);
        if (id < values.whole_quads_of.size())
            for (uint32_t quads : values.whole_quads_of[id]) whole_quads_[id].push_back(of(quads));
        if (const auto complement = values.complement(id); complement.present())
            partition_[id] = {of(complement.whole), of(complement.part)};
    }
    if (options.recognize_inverted) find_inverted(ins, values, options.wave_size);
    number_dominators(cfg);
    name_loop_left(cfg, values);
}

// CONFIDENCE: HIGH -- s_not_b64 exec, exec (s_not_b32 exec_lo in Wave32) enables the lanes that
// were off, and with those that were on they are all.
void LaneSets::find_inverted(std::span<const Rdna2Inst> ins, const cfg::ExecValues& values,
                             uint32_t wave_size) {
    const uint32_t opcode = wave_size == 32 ? 0x07 : 0x08;
    const auto is_exec = [](const Operand& operand) {
        return (operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special) &&
               operand.value == kExecWord;
    };
    for (uint32_t i = 0; i < ins.size() && i < values.exec_after.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        if (in.fmt != Rdna2Format::SOP1 || in.opcode != opcode || !is_exec(in.dst) ||
            !is_exec(in.src[0]))
            continue;
        const uint32_t after = values.exec_after[i];
        if (after < partition_.size() && values.values[after].same_as == kNone)
            partition_[after] = {kAllLanes, of(values.exec_before[i])};
    }
}

// CONFIDENCE: HIGH -- E lies within W on every pass (the relation is an induction over the loop's
// back edges, ir/cfg/exec_values), and on the way in E is W itself.
void LaneSets::name_loop_left(const cfg::GuestCfg& cfg, const cfg::ExecValues& values) {
    for (const auto& [tail, header] : cfg.back_edges) {
        if (header == 0 || left_loop_.contains(header)) continue;
        const LaneSet exec = of(values.exec_before[cfg.blocks[header].first]);
        if (exec >= block_.size() || block_[exec] != header) continue;   // the loop keeps EXEC
        LaneSet whole = kNoLanes;
        bool one = true;
        for (uint32_t pred : cfg.preds[header]) {
            if (!cfg.reachable[pred] || dominates(header, pred)) continue;
            const LaneSet incoming = of(values.exec_after[cfg.blocks[pred].last]);
            one = one && incoming != kNoLanes && (whole == kNoLanes || whole == incoming);
            whole = incoming;
        }
        if (!one || whole == kNoLanes || !within(exec, whole) || !valid_at_entry(whole, header))
            continue;
        const LaneSet left = static_cast<LaneSet>(parent_.size());
        parent_.push_back(whole);
        partition_.push_back({whole, exec});
        block_.push_back(header);
        if (partition_[exec].part == kNoLanes) partition_[exec] = {whole, left};
        left_loop_.emplace(header, LoopLeft{whole, left});
    }
}

LaneSets::LoopLeft LaneSets::left_loop(uint32_t header) const {
    const auto found = left_loop_.find(header);
    return found == left_loop_.end() ? LoopLeft{} : found->second;
}

bool LaneSets::dominates(uint32_t block, uint32_t other) const {
    return block < dom_in_.size() && other < dom_in_.size() && dom_in_[block] && dom_in_[other] &&
           dom_in_[block] <= dom_in_[other] && dom_out_[other] <= dom_out_[block];
}

// full_: which representatives enable every lane. A phi does when every incoming value does, a
// greatest fixpoint over the phis.
void LaneSets::find_full(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                         const cfg::ExecValues& values, uint32_t wave_size, bool entry_full) {
    const uint32_t count = static_cast<uint32_t>(values.values.size());
    std::vector<bool>& full = full_;
    full.assign(count, true);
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
        if (inner < whole_quads_.size() &&
            std::ranges::find(whole_quads_[inner], outer) != whole_quads_[inner].end())
            return true;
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
            analysis::join(a.domain, b.domain), a.loaded || b.loaded,
            a.mask == b.mask ? a.mask : kUnknownMask};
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
    return definition != block && dominates(definition, block);
}

Validity LaneSets::validity(const WordFact& fact, LaneSet exec) const {
    // No EXEC value known: only a fact about every lane answers.
    if (exec == kNoLanes) exec = kAllLanes;
    if (within(exec, fact.defined_in)) return Validity::Defined;
    return within(exec, fact.no_hard_in) ? Validity::Arbitrary : Validity::Hard;
}

}   // namespace prosper::gpu::ir::analysis
