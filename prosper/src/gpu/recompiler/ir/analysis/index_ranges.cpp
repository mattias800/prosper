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
#include "gpu/recompiler/ir/analysis/index_ranges.hpp"

#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/ir/analysis/word_facts.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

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
        if (!decided) return {};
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
