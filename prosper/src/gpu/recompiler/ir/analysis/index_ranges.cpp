// index_ranges.cpp -- see index_ranges.hpp.
//
// A query walks back from the reader to the one instruction that decides the word on every path and
// asks for the ranges of its operands there. Two things keep an answer true for the reader:
//
//  - Lanes. A VGPR counts only when the reader's lanes lie within the EXEC it was written under, and
//    a guard (v_cmpx) only when they lie within the EXEC it left.
//  - Time. A name of an EXEC value is its latest instance. Its definition dominates the deciding
//    instruction D, and every path back from the reader meets D first; so it was not defined again
//    in between, and the instance at D is the one the reader's lanes lie within.
//
// A scalar counter has two such instructions, its start and its step: see counted().
#include "gpu/recompiler/ir/analysis/index_ranges.hpp"

#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/ir/analysis/word_facts.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"

#include <algorithm>
#include <optional>
#include <vector>

namespace prosper::gpu::ir::analysis {
namespace {

constexpr int kDepth = 40;
constexpr uint32_t kVgprs = 256;

uint32_t vop2_opcode(const Rdna2Inst& in) {   // of either encoding, or none
    if (in.fmt == Rdna2Format::VOP2) return in.opcode;
    return in.fmt == Rdna2Format::VOP3 && in.opcode >= 0x100 && in.opcode < 0x140
               ? in.opcode - 0x100
               : UINT32_MAX;
}

bool whole_operands(const Rdna2Inst& in) {
    if (in.has_modifier || in.has_dpp || in.clamp || in.omod) return false;
    if (in.has_sdwa && (in.sdwa_dst_sel != 6 || in.sdwa_src0_sel != 6 || in.sdwa_src1_sel != 6 ||
                        in.sdwa_src0_sext || in.sdwa_src1_sext))
        return false;
    for (uint32_t k = 0; k < in.n_src; ++k)
        if (in.src_neg[k] || in.src_abs[k]) return false;
    return true;
}

IndexRange unite(IndexRange a, IndexRange b) {
    return {std::min(a.first, b.first), std::max(a.last, b.last)};
}

IndexRange sum(IndexRange a, IndexRange b) {
    if (uint64_t{a.last} + b.last > UINT32_MAX) return {};
    return {a.first + b.first, a.last + b.last};
}

IndexRange product(IndexRange a, IndexRange b) {
    if (uint64_t{a.last} * b.last > UINT32_MAX) return {};
    return {a.first * b.first, a.last * b.last};
}

class Ranges {
public:
    Ranges(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins, const WordFacts& facts)
        : cfg_(cfg), ins_(ins), facts_(facts) {}

    // `word` as `inst` finds it, in `lanes`. With kNoLanes only what holds whatever EXEC is.
    IndexRange at(uint32_t inst, WordId word, LaneSet lanes, int depth = 0) const {
        if (depth > kDepth) return {};
        const auto decided = decider(inst, word, lanes);
        if (!decided) return is_scalar(word) ? counted(inst, word, depth) : IndexRange{};
        const uint32_t by = *decided;
        if (!writes(by, word)) return guarded(by, word, depth);
        const LaneSet written = facts_.exec_before(by);
        const bool inside = lanes != kNoLanes && facts_.lanes().within(lanes, written);
        if (word >= kVgprWords && (!inside || !completes(by, word))) return {};
        return result(by, inside ? written : kNoLanes, depth);
    }

private:
    bool writes(uint32_t inst, WordId word) const {
        const StepProgram& program = facts_.program();
        const Step& step = program.steps[inst];
        return step.unknown ||
               std::ranges::any_of(program.writes_of(step), [word](const WordWrite& write) {
                   return word >= write.word &&
                          word <= (write.last == kNoWord ? write.word : write.last);
               });
    }
    bool completes(uint32_t inst, WordId word) const {
        const StepProgram& program = facts_.program();
        return std::ranges::any_of(
            program.writes_of(program.steps[inst]), [word](const WordWrite& write) {
                return write.word == word && write.rule == WriteRule::LaneComplete;
            });
    }

    // Which operand of the v_cmpx_*_u32 at `inst` bounds `word` from above, as the other's index
    // and whether the bound itself is excluded.
    struct Guard {
        uint32_t other = 0;
        bool below = false;
    };
    std::optional<Guard> guard(uint32_t inst, WordId word) const {
        const Rdna2Inst& in = ins_[inst];
        const bool compare =
            in.fmt == Rdna2Format::VOPC || (in.fmt == Rdna2Format::VOP3 && in.opcode < 0x100);
        if (!compare || word >= kVgprWords || !whole_operands(in)) return std::nullopt;
        for (const uint32_t side : {0u, 1u}) {
            if (operand_word(in.src[side]) != word) continue;
            switch (in.opcode) {
                case 0xd1:   // v_cmpx_lt_u32
                    if (side == 0) return Guard{1, true};
                    break;
                case 0xd3:   // v_cmpx_le_u32
                    if (side == 0) return Guard{1, false};
                    break;
                case 0xd4:   // v_cmpx_gt_u32
                    if (side == 1) return Guard{0, true};
                    break;
                case 0xd6:   // v_cmpx_ge_u32
                    if (side == 1) return Guard{0, false};
                    break;
                case 0xd2: return Guard{1 - side, false};   // v_cmpx_eq_u32
                default: break;
            }
        }
        return std::nullopt;
    }
    IndexRange guarded(uint32_t inst, WordId word, int depth) const {
        const auto by = guard(inst, word);
        if (!by) return {};
        IndexRange bound = operand(inst, by->other, facts_.exec_after(inst), depth);
        if (by->below && bound.last) --bound.last;   // no lane passes when it is zero
        return {0, bound.last};
    }

    // The one instruction every path back from `inst` meets first that writes `word` or guards it.
    std::optional<uint32_t> decider(uint32_t inst, WordId word, LaneSet lanes) const {
        std::optional<uint32_t> found;
        std::vector<bool> seen(cfg_.blocks.size());
        std::vector<std::pair<uint32_t, uint32_t>> work{{block_of(cfg_, inst), inst}};
        while (!work.empty()) {
            const auto [block, end] = work.back();
            work.pop_back();
            uint32_t at = end;
            bool stopped = false;
            while (at > cfg_.blocks[block].first && !stopped) {
                --at;
                stopped = writes(at, word) || (lanes != kNoLanes && guard(at, word) &&
                                               facts_.lanes().within(lanes, facts_.exec_after(at)));
            }
            if (stopped) {
                if (found && *found != at) return std::nullopt;
                found = at;
                continue;
            }
            if (block == 0) return std::nullopt;   // the value the region was entered with
            for (const uint32_t pred : cfg_.preds[block]) {
                if (!cfg_.reachable[pred] || seen[pred]) continue;
                seen[pred] = true;
                work.emplace_back(pred, cfg_.blocks[pred].last + 1);
            }
        }
        return found;
    }

    static bool is_scalar(WordId word) { return word < kVgprWords; }

    // What an edge of a scalar branch says about `word`: at most `last`, or only that it is not
    // `last + 1`.
    struct EdgeBound {
        uint32_t last = 0;
        bool only_differs = false;
        bool operator==(const EdgeBound&) const = default;
    };
    // `s_cmp_* word, constant` that decides the branch at the end of `from`, on its way to `to`.
    std::optional<EdgeBound> edge_bound(uint32_t from, uint32_t to, WordId word) const {
        const Rdna2Inst& branch = ins_[cfg_.blocks[from].last];
        if (branch.fmt != Rdna2Format::SOPP || (branch.opcode != 0x04 && branch.opcode != 0x05))
            return std::nullopt;
        const uint32_t next = branch.pc + branch.len_dwords;
        const uint32_t target = next + static_cast<uint32_t>(branch.simm16);
        const uint32_t entered = ins_[cfg_.blocks[to].first].pc;
        if (target == next || (entered != target && entered != next)) return std::nullopt;
        const bool holds = (entered == target) == (branch.opcode == 0x05);   // SCC on this edge
        for (uint32_t at = cfg_.blocks[from].last; at-- > cfg_.blocks[from].first;) {
            const Rdna2Inst& in = ins_[at];
            if (writes(at, word)) return std::nullopt;
            if (!scalar_instruction_writes_scc(in)) continue;
            if (in.fmt != Rdna2Format::SOPC || operand_word(in.src[0]) != word) return std::nullopt;
            uint32_t bound = 0;
            if (in.src[1].kind == OperandKind::InlineInt)
                bound = static_cast<uint32_t>(in.src[1].value);
            else if (in.src[1].kind == OperandKind::Literal)
                bound = in.literal;
            if (!bound || bound > kLargestCount) return std::nullopt;
            switch (in.opcode) {
                case 0x04:   // s_cmp_lt_i32, s_cmp_lt_u32
                case 0x0a: return holds ? std::optional(EdgeBound{bound - 1u}) : std::nullopt;
                case 0x05:   // s_cmp_le_i32, s_cmp_le_u32
                case 0x0b: return holds ? std::optional(EdgeBound{bound}) : std::nullopt;
                case 0x03:   // s_cmp_ge_i32, s_cmp_ge_u32
                case 0x09: return holds ? std::nullopt : std::optional(EdgeBound{bound - 1u});
                case 0x02:   // s_cmp_gt_i32, s_cmp_gt_u32
                case 0x08: return holds ? std::nullopt : std::optional(EdgeBound{bound});
                case 0x00:   // s_cmp_eq_i32, s_cmp_eq_u32
                case 0x06:
                    return holds ? std::nullopt : std::optional(EdgeBound{bound - 1u, true});
                case 0x01:   // s_cmp_lg_i32, s_cmp_lg_u32
                case 0x07:
                    return holds ? std::optional(EdgeBound{bound - 1u, true}) : std::nullopt;
                default: return std::nullopt;
            }
        }
        return std::nullopt;
    }

    // The writers of `word` that reach `inst`, each with the bound every path from it passes.
    struct Arrival {
        uint32_t writer = 0;
        std::optional<EdgeBound> bound;
        bool operator==(const Arrival&) const = default;
    };
    std::optional<std::vector<Arrival>> arrivals(uint32_t inst, WordId word) const {
        struct Walk {
            uint32_t block, end;
            std::optional<EdgeBound> bound;
        };
        std::vector<Arrival> found;
        std::vector<std::pair<uint32_t, std::optional<EdgeBound>>> seen;
        std::vector<Walk> work{{block_of(cfg_, inst), inst, std::nullopt}};
        while (!work.empty()) {
            const Walk walk = work.back();
            work.pop_back();
            uint32_t at = walk.end;
            bool stopped = false;
            while (at > cfg_.blocks[walk.block].first && !stopped) stopped = writes(--at, word);
            if (stopped) {
                if (const Arrival arrival{at, walk.bound}; std::ranges::find(found, arrival) == found.end())
                    found.push_back(arrival);
                if (found.size() > 2) return std::nullopt;
                continue;
            }
            if (walk.block == 0) return std::nullopt;
            for (const uint32_t pred : cfg_.preds[walk.block]) {
                if (!cfg_.reachable[pred]) continue;
                // The nearest branch is the last one passed, and the word has not changed since.
                const auto bound =
                    walk.bound ? walk.bound : edge_bound(pred, walk.block, word);
                if (std::ranges::find(seen, std::pair{pred, bound}) != seen.end()) continue;
                seen.emplace_back(pred, bound);
                work.push_back({pred, cfg_.blocks[pred].last + 1, bound});
            }
        }
        return found;
    }

    // The constant that `inst` adds to `word`; 0 when it does something else.
    uint32_t step_of(uint32_t inst, WordId word) const {
        const Rdna2Inst& in = ins_[inst];
        const bool adds = in.fmt == Rdna2Format::SOP2 &&
                          (in.opcode == 0x00 || in.opcode == 0x02);   // s_add_u32, s_add_i32
        if (!adds || scalar_word(in.dst.value) != word) return 0;
        for (const uint32_t side : {0u, 1u}) {
            const Operand& by = in.src[1 - side];
            if (operand_word(in.src[side]) == word && by.kind == OperandKind::InlineInt &&
                by.value > 0)
                return static_cast<uint32_t>(by.value);
        }
        return 0;
    }

    // A counter: a small start, a step by a small constant, and a compare that every path from the
    // step passes before the word is read or stepped again. By induction over the steps the word is
    // then between the start and the larger of the start and the compare's bound: a step begins at
    // such a value, cannot wrap from there, and its result gets no further unless it is in bounds.
    IndexRange counted(uint32_t inst, WordId word, int depth) const {
        const auto here = arrivals(inst, word);
        if (!here || here->size() != 2) return {};
        const bool first_steps = step_of(here->front().writer, word) != 0;
        const Arrival& again = first_steps ? here->front() : here->back();
        const Arrival& start = first_steps ? here->back() : here->front();
        const uint32_t step = again.writer, by = step_of(step, word);
        if (!by || start.writer == step || !again.bound) return {};
        const auto before_step = arrivals(step, word);
        if (!before_step) return {};
        for (const Arrival& arrival : *before_step)
            if (arrival.writer != start.writer &&
                (arrival.writer != step || arrival.bound != again.bound))
                return {};
        const IndexRange first = result(start.writer, kNoLanes, depth);
        if (first.last > kLargestCount) return {};
        if (again.bound->only_differs && (by != 1 || first.last > again.bound->last)) return {};
        return {first.first, std::max(first.last, again.bound->last)};
    }
    static constexpr uint32_t kLargestCount = 1u << 16;

    static WordId operand_word(const Operand& operand) {
        if (operand.kind == OperandKind::VGPR) return vgpr_word(operand.value);
        if (operand.kind == OperandKind::SGPR ||
            (operand.kind == OperandKind::Special &&
             (operand.value == 106 || operand.value == 107 || operand.value == 124)))
            return scalar_word(operand.value);
        return kUnknownWord;
    }
    IndexRange operand(uint32_t inst, uint32_t source, LaneSet lanes, int depth) const {
        const Rdna2Inst& in = ins_[inst];
        const Operand& from = in.src[source];
        if (from.kind == OperandKind::InlineInt) {
            const auto value = static_cast<uint32_t>(from.value);
            return {value, value};
        }
        if (from.kind == OperandKind::Literal) return {in.literal, in.literal};
        const WordId word = operand_word(from);
        return word == kUnknownWord ? IndexRange{} : at(inst, word, lanes, depth + 1);
    }

    IndexRange result(uint32_t inst, LaneSet lanes, int depth) const {
        const Rdna2Inst& in = ins_[inst];
        if (facts_.program().steps[inst].unknown || !whole_operands(in)) return {};
        const auto from = [&](uint32_t source) { return operand(inst, source, lanes, depth); };
        const auto lower_of = [&] { return IndexRange{0, std::min(from(0).last, from(1).last)}; };
        if (in.fmt == Rdna2Format::SOP1) return in.opcode == 0x03 ? from(0) : IndexRange{};
        if (in.fmt == Rdna2Format::SOP2) switch (in.opcode) {
                case 0x00:   // s_add_u32
                case 0x02: return sum(from(0), from(1));   // s_add_i32
                case 0x07:   // s_min_u32
                case 0x0e: return lower_of();   // s_and_b32
                case 0x1e: {   // s_lshl_b32
                    const IndexRange by = from(1);
                    if (by.first != by.last) return {};
                    const uint32_t scale = 1u << (by.first & 31u);
                    return product(from(0), {scale, scale});
                }
                case 0x26: return product(from(0), from(1));   // s_mul_i32
                case 0x27: {   // s_bfe_u32: S1[22:16] bits of S0
                    const IndexRange field = from(1);
                    const uint32_t bits = field.first >> 16 & 0x7fu;
                    if (field.first != field.last || bits >= 32) return {};
                    return {0, (1u << bits) - 1u};
                }
                default: return {};
            }
        // v_mov_b32 and v_readfirstlane_b32: a value some lane of `lanes` has.
        if (in.fmt == Rdna2Format::VOP1)
            return in.opcode == 0x01 || in.opcode == 0x02 ? from(0) : IndexRange{};
        switch (vop2_opcode(in)) {
            case 0x01: return unite(from(0), from(1));   // v_cndmask_b32
            case 0x13:   // v_min_u32
            case 0x1b: return lower_of();   // v_and_b32
            case 0x25: return sum(from(0), from(1));   // v_add_nc_u32
            default: return {};
        }
    }

    const cfg::GuestCfg& cfg_;
    std::span<const Rdna2Inst> ins_;
    const WordFacts& facts_;
};

}   // namespace

IndexRanges relative_index_ranges(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                                  const WordFacts& facts, uint32_t allocated_vgprs) {
    // CONFIDENCE: HIGH -- a source past the allocation is VGPR0 and a destination there is none
    // (ISA 70648 3.6.1): neither is the register this names.
    const uint32_t registers = allocated_vgprs ? std::min(allocated_vgprs, kVgprs) : kVgprs;
    IndexRanges found;
    const Ranges ranges(cfg, ins, facts);
    for (uint32_t block = 0; block < cfg.blocks.size(); ++block) {
        if (!cfg.reachable[block]) continue;
        for (uint32_t inst = cfg.blocks[block].first; inst <= cfg.blocks[block].last; ++inst) {
            const Rdna2Inst& in = ins[inst];
            const auto relative = rdna2_instruction_effects(in).m0_relative;
            const bool reads = relative == Rdna2M0Relative::Source;
            const bool writes = relative == Rdna2M0Relative::Destination;
            const Operand& base = reads ? in.src[0] : in.dst;
            if (in.fmt != Rdna2Format::VOP1 || (!reads && !writes) || in.has_modifier ||
                base.kind != OperandKind::VGPR)
                continue;
            const LaneSet lanes = facts.exec_before(inst);
            if (lanes == kNoLanes) continue;
            const IndexRange range = ranges.at(inst, kM0Word, lanes);
            if (uint64_t{range.last} + static_cast<uint32_t>(base.value) < registers)
                found.emplace(in.pc, range);
        }
    }
    return found;
}

}   // namespace prosper::gpu::ir::analysis
