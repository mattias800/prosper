// lane_flags.cpp -- see lane_flags.hpp.
#include "gpu/recompiler/ir/analysis/lane_flags.hpp"

#include "gpu/recompiler/rdna2_cfg_registers.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <optional>

namespace prosper::gpu::ir::analysis {

using cfg::kNone;

namespace {

// In the lanes of `whole` that are not in `set`, the register is zero.
struct ZeroFact {
    LaneSet whole = kNoLanes, set = kNoLanes;
};
constexpr size_t kMaxFacts = 4;   // of one register; one more is only a proof not made
using Zeroes = std::map<int, std::vector<ZeroFact>>;   // by VGPR

bool plain_dwords(const Rdna2Inst& in) {
    const auto set = [](const auto& flags) {
        return std::ranges::any_of(flags, [](bool flag) { return flag; });
    };
    return !in.has_dpp && in.sdwa_dst_sel == 6 && in.sdwa_src0_sel == 6 && in.sdwa_src1_sel == 6 &&
           !in.sdwa_src0_sext && !in.sdwa_src1_sext && !set(in.src_neg) && !set(in.src_abs) &&
           !in.clamp && !in.omod;
}

bool is_zero(const Operand& operand) {
    return operand.kind == OperandKind::InlineInt && operand.value == 0;
}

// The VGPR that a compare finds nonzero in exactly the lanes it selects, or -1.
int tested_flag(const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::VOPC || !plain_dwords(in)) return -1;
    const uint32_t compare = in.opcode & ~0x10u;   // V_CMPX is V_CMP + 0x10
    const bool differ = compare == 0xc5 || compare == 0x85;   // v_cmp_ne_u32, v_cmp_ne_i32
    if (in.src[1].kind == OperandKind::VGPR && is_zero(in.src[0]) &&
        (differ || compare == 0xc1))   // 0 < v
        return in.src[1].value;
    if (in.src[0].kind == OperandKind::VGPR && is_zero(in.src[1]) &&
        (differ || compare == 0xc4))   // v > 0
        return in.src[0].value;
    return -1;
}

class Flags {
public:
    Flags(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins, const cfg::ExecValues& values,
          const LaneSets& lanes, uint32_t wave_size)
        : cfg_(cfg), ins_(ins), values_(values), lanes_(lanes), wave_size_(wave_size) {}

    std::vector<std::pair<LaneSet, LaneSet>> run() {
        if (std::ranges::none_of(ins_, [](const auto& in) { return tested_flag(in) >= 0; }))
            return {};
        solve();
        for (uint32_t block : cfg_.rpo) {
            Zeroes state = entry_[block];
            for (uint32_t i = cfg_.blocks[block].first; i <= cfg_.blocks[block].last; ++i) {
                relate(i, state);
                step(i, state);
            }
        }
        return std::move(found_);
    }

private:
    bool holds(const std::vector<ZeroFact>& known, const ZeroFact& fact) const {
        return std::ranges::any_of(known, [&](const ZeroFact& have) {
            return lanes_.within(fact.whole, have.whole) && lanes_.within(have.set, fact.set);
        });
    }

    void add(std::vector<ZeroFact>& known, const ZeroFact& fact) const {
        if (fact.whole == kNoLanes || lanes_.within(fact.whole, fact.set) || holds(known, fact))
            return;
        std::erase_if(known, [&](const ZeroFact& have) { return holds({fact}, have); });
        if (known.size() < kMaxFacts) known.push_back(fact);
    }

    // The sets outside each of which the operand is zero, in the lanes of `exec`.
    std::vector<LaneSet> nonzero_in(const Operand& operand, LaneSet exec,
                                    const Zeroes& state) const {
        if (is_zero(operand)) return {kNoLanes};
        std::vector<LaneSet> sets;
        if (operand.kind != OperandKind::VGPR) return sets;
        if (const auto known = state.find(operand.value); known != state.end())
            for (const ZeroFact& fact : known->second)
                if (lanes_.within(exec, fact.whole)) sets.push_back(fact.set);
        return sets;
    }

    // The same for what an instruction writes to its VGPR.
    std::vector<LaneSet> result_nonzero_in(uint32_t inst, LaneSet exec, const Zeroes& state) const {
        const Rdna2Inst& in = ins_[inst];
        if (!plain_dwords(in)) return {};
        const auto source = [&](size_t k) { return nonzero_in(in.src[k], exec, state); };
        const bool vop2 = in.fmt == Rdna2Format::VOP2, vop3 = in.fmt == Rdna2Format::VOP3;
        if (in.fmt == Rdna2Format::VOP1 && in.opcode == 0x01) return source(0);   // v_mov_b32
        if ((vop2 && in.opcode == 0x01) || (vop3 && in.opcode == 0x101)) {   // v_cndmask_b32
            const uint32_t mask = values_.operands[inst].left;
            if (!is_zero(in.src[0]) || mask == kNone) return {};
            return {lanes_.of(mask)};
        }
        const bool conjunction = (vop2 && in.opcode == 0x1b) || (vop3 && in.opcode == 0x11b);
        const bool disjunction = (vop2 && in.opcode == 0x1c) || (vop3 && in.opcode == 0x11c);
        if (!conjunction && !disjunction) return {};
        std::vector<LaneSet> a = source(0);
        const std::vector<LaneSet> b = source(1);
        if (conjunction) {   // v_and_b32: zero where either is
            a.insert(a.end(), b.begin(), b.end());
            return a;
        }
        std::vector<LaneSet> either;   // v_or_b32: zero where both are
        for (const LaneSet x : a)
            for (const LaneSet y : b)
                if (lanes_.within(x, y))
                    either.push_back(y);
                else if (lanes_.within(y, x))
                    either.push_back(x);
        return either;
    }

    // CONFIDENCE: HIGH -- a VGPR write reaches only lanes in EXEC (ISA 70648 3.3), v_writelane_b32
    // apart. The lanes it reaches are zero outside each set of `nonzero`; the others keep what
    // they were.
    void step(uint32_t inst, Zeroes& state) const {
        const Rdna2Inst& in = ins_[inst];
        const LaneSet exec = lanes_.of(values_.exec_before[inst]);
        const std::vector<LaneSet> nonzero = result_nonzero_in(inst, exec, state);
        const bool any_lane =
            exec == kNoLanes || (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361);
        std::vector<int> written;
        for_each_possible_vector_write(in, 255, [&](int vgpr) { written.push_back(vgpr); });
        for (const int vgpr : written) {
            auto& known = state[vgpr];
            std::erase_if(known, [&](const ZeroFact& fact) {
                return any_lane || !(lanes_.within(exec, fact.set) ||
                                     std::ranges::any_of(nonzero, [&](LaneSet set) {
                                         return lanes_.within(set, fact.set);
                                     }));
            });
            for (const LaneSet set : nonzero)
                if (!any_lane) add(known, {exec, set});
            if (known.empty()) state.erase(vgpr);
        }
        if (const int flag = tested_flag(in); flag >= 0 && selected(inst) != kNoLanes)
            add(state[flag], {exec, selected(inst)});
    }

    LaneSet selected(uint32_t inst) const {
        const auto& defined = values_.defined[inst];
        return defined.size() == 1 ? lanes_.of(defined.front().second) : kNoLanes;
    }

    void relate(uint32_t inst, const Zeroes& state) {
        const Rdna2Inst& in = ins_[inst];
        const LaneSet exec = lanes_.of(values_.exec_before[inst]);
        const LaneSet result = selected(inst);
        if (result == kNoLanes) return;
        if (const int flag = tested_flag(in); flag >= 0) {
            const auto known = state.find(flag);
            if (known == state.end()) return;
            for (const ZeroFact& fact : known->second)
                if (lanes_.within(exec, fact.whole)) found(result, fact.set);
            return;
        }
        // An intersection lies within both masks; the EXEC values keep one of the two.
        const cfg::MaskOperands& masks = values_.operands[inst];
        const uint32_t narrow = wave_size_ == 32 ? 1 : 0;
        if (in.fmt == Rdna2Format::SOP2 && in.opcode == kSop2OpcodeAndB64 - narrow) {
            found(result, lanes_.of(masks.left));
            found(result, lanes_.of(masks.right));
        } else if (in.fmt == Rdna2Format::SOP1 && in.opcode == (narrow ? 0x3cu : 0x24u)) {
            found(result, lanes_.of(masks.left));   // s_and_saveexec
        }
    }

    void found(LaneSet inner, LaneSet outer) {
        if (outer != kNoLanes && !lanes_.within(inner, outer)) found_.emplace_back(inner, outer);
    }

    Zeroes join(uint32_t block) const {
        Zeroes joined;
        std::vector<const Zeroes*> ways;
        for (uint32_t pred : cfg_.preds[block])
            if (const auto& exit = exit_[pred]; exit && cfg_.reachable[pred])
                ways.push_back(&*exit);
        if (ways.empty() || block == cfg_.rpo.front()) return joined;
        const auto on_every_way = [&](int vgpr, const ZeroFact& fact) {
            return std::ranges::all_of(ways, [&](const Zeroes* way) {
                const auto known = way->find(vgpr);
                return known != way->end() && holds(known->second, fact);
            });
        };
        for (const Zeroes* way : ways)
            for (const auto& [vgpr, facts] : *way)
                for (const ZeroFact& fact : facts)
                    if (lanes_.valid_at_entry(fact.whole, block) &&
                        lanes_.valid_at_entry(fact.set, block) && on_every_way(vgpr, fact))
                        add(joined[vgpr], fact);
        std::erase_if(joined, [](const auto& entry) { return entry.second.empty(); });
        return joined;
    }

    bool implies(const Zeroes& state, const Zeroes& claims) const {
        return std::ranges::all_of(claims, [&](const auto& entry) {
            const auto known = state.find(entry.first);
            return known != state.end() &&
                   std::ranges::all_of(entry.second, [&](const ZeroFact& fact) {
                       return holds(known->second, fact);
                   });
        });
    }

    // From the entry on, ways not yet taken left out. What an entry claims only gets weaker, so
    // this ends.
    void solve() {
        entry_.resize(cfg_.blocks.size());
        exit_.resize(cfg_.blocks.size());
        for (bool changed = true; changed;) {
            changed = false;
            for (uint32_t block : cfg_.rpo) {
                Zeroes state = join(block);
                if (exit_[block]) {
                    for (auto& [vgpr, facts] : state) {
                        const auto before = entry_[block].find(vgpr);
                        std::erase_if(facts, [&](const ZeroFact& fact) {
                            return before == entry_[block].end() || !holds(before->second, fact);
                        });
                    }
                    std::erase_if(state, [](const auto& entry) { return entry.second.empty(); });
                    if (implies(state, entry_[block])) continue;
                }
                entry_[block] = state;
                for (uint32_t i = cfg_.blocks[block].first; i <= cfg_.blocks[block].last; ++i)
                    step(i, state);
                exit_[block] = std::move(state);
                changed = true;
            }
        }
    }

    const cfg::GuestCfg& cfg_;
    std::span<const Rdna2Inst> ins_;
    const cfg::ExecValues& values_;
    const LaneSets& lanes_;
    uint32_t wave_size_;
    std::vector<Zeroes> entry_;
    std::vector<std::optional<Zeroes>> exit_;
    std::vector<std::pair<LaneSet, LaneSet>> found_;
};

}   // namespace

std::vector<std::pair<LaneSet, LaneSet>> flag_subsets(const cfg::GuestCfg& cfg,
                                                      std::span<const Rdna2Inst> ins,
                                                      const cfg::ExecValues& values,
                                                      const LaneSets& lanes, uint32_t wave_size) {
    return Flags(cfg, ins, values, lanes, wave_size).run();
}

}   // namespace prosper::gpu::ir::analysis
