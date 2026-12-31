// lane_sets.cpp -- see lane_sets.hpp.
#include "gpu/recompiler/ir/analysis/lane_sets.hpp"

#include "gpu/recompiler/ir/analysis/lane_flags.hpp"
#include "gpu/recompiler/ir/analysis/state_words.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <algorithm>
#include <array>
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
    partitions_.resize(count);
    block_.resize(count);
    find_full(cfg, ins, values, options.wave_size, options.entry_full);
    if (options.recognize_full && options.known_lanes)
        known_ = known_lanes(cfg, ins, values, full_, options.wave_size, options.v0);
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
            partitions_[id].push_back({of(complement.whole), of(complement.part)});
    }
    if (options.recognize_inverted) find_inverted(ins, values, options.wave_size);
    number_dominators(cfg);
    name_loop_left(cfg, ins, values, options.wave_size);
    if (options.follow_flags) follow_flags(cfg, ins, values, options.wave_size);
    final_ = true;
    wider_.resize(parent_.size());
}

// One relation can be what the next one needs. Stopping early only leaves some unproved.
void LaneSets::follow_flags(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                            const cfg::ExecValues& values, uint32_t wave_size) {
    for (int round = 0; round < 4; ++round) {
        bool more = false;
        for (const auto& [inner, outer] : flag_subsets(cfg, ins, values, *this, wave_size))
            if (!within(inner, outer) && !within(outer, inner)) {
                also_within_[inner].push_back(outer);
                more = true;
            }
        if (!more) return;
    }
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
        if (after < partitions_.size() && values.values[after].same_as == kNone)
            partitions_[after].push_back({kAllLanes, of(values.exec_before[i])});
    }
}

// The one EXEC every way into the loop has.
LaneSets::LoopLeft LaneSets::entered_mask(const cfg::GuestCfg& cfg, const cfg::ExecValues& values,
                                          uint32_t header) const {
    LoopLeft loop;
    for (uint32_t pred : cfg.preds[header]) {
        if (!cfg.reachable[pred] || dominates(header, pred)) continue;
        const LaneSet incoming = of(values.exec_after[cfg.blocks[pred].last]);
        if (incoming == kNoLanes || (loop.whole != kNoLanes && loop.whole != incoming)) return {};
        loop.whole = incoming;
    }
    const LaneSet exec = of(values.exec_before[cfg.blocks[header].first]);
    if (loop.whole == kNoLanes || !within(exec, loop.whole) || !valid_at_entry(loop.whole, header))
        return {};
    for (uint32_t pred : cfg.preds[header]) loop.incoming.emplace(pred, loop.whole);
    return loop;
}

namespace {
bool mask_operation(const Rdna2Inst& in, uint32_t wide, uint32_t wave_size) {
    return in.fmt == Rdna2Format::SOP2 && in.opcode == wide - (wave_size == 32 ? 1u : 0u);
}

bool is_exec_operand(const Operand& operand) {
    return (operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special) &&
           operand.value == kExecWord;
}

// `mask` in `block`: where s_cselect made it from EXEC and zero, and a branch on it being zero does
// not lead here, it is that EXEC.
uint32_t selected_exec(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                       const cfg::ExecValues& values, const LaneSets& lanes, uint32_t mask,
                       uint32_t block, uint32_t wave_size) {
    mask = values.representative(mask);
    const ExecValue& value = values.values[mask];
    if (value.kind != ExecValue::Kind::Write || value.inst >= ins.size()) return mask;
    const Rdna2Inst& select = ins[value.inst];
    if (!mask_operation(select, kSop2OpcodeCselectB64, wave_size) ||
        !is_exec_operand(select.src[0]) || select.src[1].kind != OperandKind::InlineInt ||
        select.src[1].value != 0)
        return mask;
    const auto zero_leaves = [&](uint32_t from) {
        const uint32_t last = cfg.blocks[from].last;
        const Rdna2Inst& branch = ins[last];
        if (branch.fmt != Rdna2Format::SOPP || (branch.opcode != 0x06 && branch.opcode != 0x08))
            return false;   // s_cbranch_vccz, s_cbranch_execz
        const uint32_t tested =
            branch.opcode == 0x06 ? values.vcc_out[from] : values.exec_after[last];
        return tested != kNone && values.representative(tested) == mask;
    };
    for (uint32_t at = 0; at < cfg.blocks.size(); ++at) {
        if (cfg.preds[at].size() != 1 || !lanes.dominates(at, block)) continue;
        const uint32_t from = cfg.preds[at].front();
        if (cfg.reachable[from] && cfg.blocks[at].first == cfg.blocks[from].last + 1 &&
            zero_leaves(from))
            return values.exec_before[value.inst];
    }
    return mask;
}
}   // namespace

// Whether `exec` lies within `mask`, given that `header_exec` lies within `header_mask`.
// CONFIDENCE: HIGH -- A op C lies within B op C where A lies within B, for AND and ANDN2. The two are
// of one block, so C is the same instance in both.
struct CarriedInclusion {
    std::span<const Rdna2Inst> ins;
    const cfg::ExecValues& values;
    uint32_t wave_size;
    uint32_t header_exec, header_mask;   // representatives

    bool holds(uint32_t exec, uint32_t mask, int depth = 0) const {
        constexpr int kDepth = 64;
        if (exec == kNone || mask == kNone || depth > kDepth) return false;
        exec = values.representative(exec);
        mask = values.representative(mask);
        if (exec == mask || (exec == header_exec && mask == header_mask)) return true;
        const uint32_t exec_from = narrowed_from(exec), mask_from = narrowed_from(mask);
        if (exec_from != kNone && mask_from != kNone) {
            const uint32_t a = values.values[exec].inst, b = values.values[mask].inst;
            if (ins[a].opcode == ins[b].opcode &&
                values.values[exec].block == values.values[mask].block &&
                values.representative(values.operands[a].right) ==
                    values.representative(values.operands[b].right) &&
                holds(exec_from, mask_from, depth + 1))
                return true;
        }
        return holds(values.subset_of[exec], mask, depth + 1);
    }

private:
    // The left operand of the AND or ANDN2 that made `mask`, or kNone.
    uint32_t narrowed_from(uint32_t mask) const {
        const ExecValue& value = values.values[mask];
        if (value.kind != ExecValue::Kind::Write || value.inst >= ins.size()) return kNone;
        const cfg::MaskOperands& operands = values.operands[value.inst];
        if (operands.right == kNone ||
            (!mask_operation(ins[value.inst], kSop2OpcodeAndB64, wave_size) &&
             !mask_operation(ins[value.inst], kSop2OpcodeAndn2B64, wave_size)))
            return kNone;
        return operands.left;
    }
};

// A waterfall takes the lanes it is about to serve, or those it has served, out of EXEC and of a
// mask W it carries, in either order: X = E op C, Y = W op C. W differs between the ways to the
// header and holds EXEC on each of them.
LaneSets::LoopLeft LaneSets::carried_mask(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                                          const cfg::ExecValues& values, uint32_t header,
                                          uint32_t wave_size) const {
    for (const cfg::ExecValues::MaskPhi& phi : values.mask_phis) {
        if (phi.block != header) continue;
        LoopLeft loop;
        loop.whole = of(phi.value);
        const uint32_t exec = values.exec_before[cfg.blocks[header].first];
        const CarriedInclusion inclusion{ins, values, wave_size, values.representative(exec),
                                         values.representative(phi.value)};
        const bool holds = std::ranges::all_of(phi.incoming, [&](const auto& way) {
            const LaneSet mask = way.second == kNone ? kNoLanes : of(way.second);
            loop.incoming.emplace(way.first, mask);
            const uint32_t there = values.exec_after[cfg.blocks[way.first].last];
            return mask != kNoLanes &&
                   (within(of(there), mask) ||
                    (dominates(header, way.first) && inclusion.holds(there, way.second)));
        });
        if (holds && find_narrowed(cfg, ins, values, header, wave_size, loop)) return loop;
    }
    return {};
}

bool LaneSets::find_narrowed(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                             const cfg::ExecValues& values, uint32_t header, uint32_t wave_size,
                             LoopLeft& loop) const {
    const auto written = [&](uint32_t inst) {
        const auto& defined = values.defined[inst];
        return defined.size() == 1 ? defined.front().second : kNone;
    };
    const LaneSet exec = of(values.exec_before[cfg.blocks[header].first]);
    for (uint32_t block = 0; block < cfg.blocks.size(); ++block) {
        if (!cfg.reachable[block] || !dominates(header, block)) continue;
        uint32_t narrowed = kNone, carried = kNone;   // X's instruction, and Y's
        const auto same_loss = [&](uint32_t exec_at, uint32_t mask_at) {
            return exec_at != kNone && mask_at != kNone &&
                   ins[exec_at].opcode == ins[mask_at].opcode &&
                   values.representative(values.operands[exec_at].right) ==
                       values.representative(values.operands[mask_at].right);
        };
        for (uint32_t i = cfg.blocks[block].first; i <= cfg.blocks[block].last; ++i) {
            const Rdna2Inst& in = ins[i];
            const cfg::MaskOperands& operands = values.operands[i];
            if ((!mask_operation(in, kSop2OpcodeAndB64, wave_size) &&
                 !mask_operation(in, kSop2OpcodeAndn2B64, wave_size)) ||
                operands.left == kNone || operands.right == kNone || written(i) == kNone)
                continue;
            if (of(selected_exec(cfg, ins, values, *this, operands.left, block, wave_size)) ==
                exec) {
                narrowed = i;
            } else if (of(operands.left) == loop.whole) {
                carried = i;
            } else {
                continue;
            }
            if (same_loss(narrowed, carried))
                loop.narrowed.emplace_back(of(written(narrowed)), of(written(carried)));
        }
    }
    return !loop.narrowed.empty();
}

// CONFIDENCE: HIGH -- E lies within W on every pass: the EXEC the loop was entered with by an
// induction over its back edges (ir/cfg/exec_values), a carried mask because each edge says so.
// With L = W & ~E and op AND or ANDN2, Y = X | (L op C), so X and L cover Y.
void LaneSets::name_loop_left(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                              const cfg::ExecValues& values, uint32_t wave_size) {
    for (const auto& [tail, header] : cfg.back_edges) {
        if (header == 0 || left_loops_.contains(header)) continue;
        const LaneSet exec = of(values.exec_before[cfg.blocks[header].first]);
        if (exec >= block_.size() || block_[exec] != header) continue;   // the loop keeps EXEC
        LoopLeft entered = entered_mask(cfg, values, header);
        LoopLeft carried = carried_mask(cfg, ins, values, header, wave_size);
        if (carried.whole != kNoLanes && !within(carried.whole, entered.whole)) entered = {};
        LaneSet wider = kNoLanes;
        std::array both{std::move(entered), std::move(carried)};
        for (LoopLeft& loop : both) {
            if (loop.whole == kNoLanes || loop.whole == exec) continue;
            loop.left = static_cast<LaneSet>(parent_.size());
            parent_.push_back(loop.whole);
            partitions_.push_back({{loop.whole, exec}});
            block_.push_back(header);
            partitions_[exec].push_back({loop.whole, loop.left});
            // E lies within W, and so E op C within W op C.
            const auto record_within = [&](LaneSet inner, LaneSet outer) {
                if (!within(inner, outer) && !within(outer, inner))
                    also_within_[inner].push_back(outer);
            };
            record_within(exec, loop.whole);
            for (const auto& [part, whole] : loop.narrowed) {
                if (part >= partitions_.size()) continue;
                partitions_[part].push_back({whole, loop.left});
                record_within(part, whole);
            }
            // CONFIDENCE: HIGH -- W & ~E lies within V & ~E where W lies within V.
            if (wider != kNoLanes) also_within_[loop.left].push_back(wider);
            wider = loop.left;
            left_loops_[header].push_back(std::move(loop));
        }
    }
}

std::span<const LaneSets::LoopLeft> LaneSets::left_loops(uint32_t header) const {
    const auto found = left_loops_.find(header);
    return found == left_loops_.end() ? std::span<const LoopLeft>{} : found->second;
}

bool LaneSets::dominates(uint32_t block, uint32_t other) const {
    return block < dom_in_.size() && other < dom_in_.size() && dom_in_[block] && dom_in_[other] &&
           dom_in_[block] <= dom_in_[other] && dom_out_[other] <= dom_out_[block];
}

namespace {
// CONFIDENCE: HIGH -- S_ORN2_SAVEEXEC (ISA 70648 12.3): EXEC = S0 | ~EXEC, every lane when EXEC lies
// within S0. A wave operation (a prefix sum over the lanes that are on) starts so.
bool or_not_exec_is_full(const Rdna2Inst& in, const cfg::ExecValues& values, uint32_t inst,
                         uint32_t wave_size) {
    const uint32_t opcode =
        wave_size == 32 ? kSop1OpcodeOrn2SaveexecB32 : kSop1OpcodeOrn2SaveexecB64;
    const uint32_t mask = values.operands[inst].left, exec = values.exec_before[inst];
    return in.fmt == Rdna2Format::SOP1 && in.opcode == opcode && mask != kNone && exec != kNone &&
           values.within(exec, mask);
}
}   // namespace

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
                   (or_not_exec_is_full(ins[value.inst], values, value.inst, wave_size) ||
                    vector_exec_is_full_after_write(
                        ins[value.inst], full_value(values.exec_before[value.inst]), wave_size));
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
    // CONFIDENCE: HIGH -- a set may lie in a union without lying in one member; that is not seen.
    if (is_union(inner))
        return std::ranges::all_of(unions_[inner - kFirstUnion],
                                   [&](LaneSet member) { return within(member, outer); });
    if (is_union(outer))
        return std::ranges::any_of(unions_[outer - kFirstUnion],
                                   [&](LaneSet member) { return within(inner, member); });
    if (!final_ || inner >= parent_.size() || outer >= parent_.size())
        return named_within(inner, outer);
    return wider_than(inner)[outer];
}

// named_within() for every outer set in one walk.
const std::vector<bool>& LaneSets::wider_than(LaneSet set) const {
    std::vector<bool>& row = wider_[set];
    if (!row.empty()) return row;
    row.resize(parent_.size());
    const auto add = [&](LaneSet outer) {
        if (outer < row.size()) row[outer] = true;
    };
    for (size_t hop = 0; hop < parent_.size() && set < parent_.size(); ++hop) {
        if (set < whole_quads_.size()) std::ranges::for_each(whole_quads_[set], add);
        if (const auto also = also_within_.find(set); also != also_within_.end())
            for (const LaneSet wider : also->second) {
                add(wider);
                for (LaneSet outer = 0; outer < row.size(); ++outer)
                    if (!row[outer] && within(wider, outer)) row[outer] = true;
            }
        set = parent_[set];
        add(set);
    }
    return row;
}

bool LaneSets::named_within(LaneSet inner, LaneSet outer) const {
    // The relation is acyclic by construction; the bound only keeps a defect from hanging.
    for (size_t hop = 0; hop < parent_.size() && inner < parent_.size(); ++hop) {
        if (inner < whole_quads_.size() &&
            std::ranges::find(whole_quads_[inner], outer) != whole_quads_[inner].end())
            return true;
        if (!also_within_.empty())
            if (const auto also = also_within_.find(inner); also != also_within_.end())
                for (const LaneSet wider : also->second)
                    if (within(wider, outer)) return true;
        inner = parent_[inner];
        if (inner == outer) return true;
    }
    return false;
}

std::vector<LaneSet> LaneSets::members(LaneSet set) const {
    if (is_union(set)) return unions_[set - kFirstUnion];
    return set == kNoLanes ? std::vector<LaneSet>{} : std::vector<LaneSet>{set};
}

LaneSet LaneSets::name_union(std::vector<LaneSet> sets) const {
    std::ranges::sort(sets);
    sets.erase(std::ranges::unique(sets).begin(), sets.end());
    std::vector<LaneSet> widest;
    widest.reserve(sets.size());
    for (const LaneSet set : sets)
        if (std::ranges::none_of(sets, [&](LaneSet other) {
                // Of two that hold each other the first stands for both.
                return other != set && within(set, other) && (other < set || !within(other, set));
            }))
            widest.push_back(set);
    if (widest.empty()) return kNoLanes;
    if (widest.size() == 1) return widest.front();
    const auto [name, fresh] =
        union_names_.try_emplace(widest, kFirstUnion + static_cast<LaneSet>(unions_.size()));
    if (fresh) unions_.push_back(std::move(widest));
    return name->second;
}

LaneSet LaneSets::meet(LaneSet a, LaneSet b) const {
    if (within(a, b)) return a;
    if (within(b, a)) return b;
    if (!is_union(a) && !is_union(b)) return kNoLanes;
    std::vector<LaneSet> both;
    for (const LaneSet left : members(a))
        for (const LaneSet right : members(b))
            if (const LaneSet narrower = meet(left, right); narrower != kNoLanes)
                both.push_back(narrower);
    return name_union(std::move(both));
}

LaneSet LaneSets::named_at(LaneSet set, uint32_t block) const {
    if (!is_union(set)) return valid_at_entry(set, block) ? set : kNoLanes;
    std::vector<LaneSet> named = members(set);
    std::erase_if(named, [&](LaneSet member) { return !valid_at_entry(member, block); });
    return name_union(std::move(named));
}

bool LaneSets::holds_lane(LaneSet set, int lane) const {
    if (is_union(set))
        return std::ranges::any_of(unions_[set - kFirstUnion],
                                   [&](LaneSet member) { return holds_lane(member, lane); });
    return set == kAllLanes || (set < known_.size() && (known_[set].on >> lane & 1));
}

int LaneSets::first_lane(LaneSet set) const {
    if (known_.empty() || is_union(set)) return -1;   // no launch whose lanes are numbered from 0
    if (set == kAllLanes) return 0;
    return set < known_.size() ? first_lane_of(known_[set]) : -1;
}

WordFact LaneSets::join(const WordFact& a, const WordFact& b) const {
    return {meet(a.defined_in, b.defined_in), meet(a.no_hard_in, b.no_hard_in),
            analysis::join(a.domain, b.domain), a.loaded || b.loaded,
            a.mask == b.mask ? a.mask : kUnknownMask};
}

std::span<const LaneSets::Partition> LaneSets::partitions(LaneSet exec) const {
    return exec < partitions_.size() ? std::span<const Partition>(partitions_[exec])
                                     : std::span<const Partition>();
}

LaneSet LaneSets::unite(LaneSet old, LaneSet exec) const {
    if (within(exec, old)) return old;
    std::vector<LaneSet> sets = members(old);
    const auto held = [&](LaneSet set) {
        return std::ranges::any_of(sets, [&](LaneSet has) { return within(set, has); });
    };
    for (const LaneSet set : members(exec))
        if (!held(set)) sets.push_back(set);
    // A whole can itself be the second arm of a wider partition, so its turn comes too.
    for (size_t at = 0; at < sets.size(); ++at)
        for (const Partition& split : partitions(sets[at]))
            if (held(split.part) && !held(split.whole)) {
                if (split.whole == kAllLanes) return kAllLanes;
                sets.push_back(split.whole);
                at = SIZE_MAX;   // an earlier set may be the other arm of this one
                break;
            }
    // The latest are kept: `exec`, and the wholes made with it.
    const LaneSet united = name_union(sets);
    if (!is_union(united) || members(united).size() <= kMaxMembers) return united;
    std::erase_if(sets, [&](LaneSet set) {
        return std::ranges::any_of(sets, [&](LaneSet other) {
            return other != set && within(set, other) && !within(other, set);
        });
    });
    sets.erase(sets.begin(), sets.end() - kMaxMembers);
    return name_union(std::move(sets));
}

bool LaneSets::valid_at_entry(LaneSet set, uint32_t block) const {
    if (set == kNoLanes || set == kAllLanes) return true;
    if (is_union(set)) return named_at(set, block) == set;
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
