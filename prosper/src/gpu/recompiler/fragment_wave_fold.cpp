// fragment_wave_fold.cpp -- see fragment_wave_fold.hpp.
#include "gpu/recompiler/fragment_wave_fold.hpp"

#include "gpu/recompiler/ir/analysis/memory_writes.hpp"
#include "gpu/recompiler/ir/analysis/steps.hpp"
#include "gpu/recompiler/ir/analysis/value_uses.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <algorithm>
#include <optional>
#include <span>

namespace prosper::gpu {
namespace {

using namespace ir::analysis;

constexpr uint32_t kNop = 0xbf800000u;
constexpr uint32_t kVcc = 106;

struct Operation {
    WaveFoldOp op;
    uint32_t vector, scalar;   // the VOP2 and the SOP2 without operands
    uint32_t nothing;   // the source operand that changes nothing
};
constexpr Operation kOperations[] = {
    {WaveFoldOp::Min, 0x26000000u, 0x83800000u, 193u},   // v_min_u32, s_min_u32, -1
    {WaveFoldOp::Or, 0x38000000u, 0x88000000u, 128u},   // v_or_b32, s_or_b32, 0
};

struct Width {
    uint32_t save_all;   // s_orn2_saveexec D, exec
    uint32_t to_exec;   // s_mov exec, _
    uint32_t words;   // of a lane mask
    uint32_t low_lane, high_lane;
};
constexpr Width kWave64{0xbe80287eu, 0xbefe0400u, 2, 31, 63};
constexpr Width kWave32{0xbe80407eu, 0xbefe0300u, 1, 15, 31};

struct Fold {
    size_t first = 0, restore = 0;   // s_orn2_saveexec and s_mov exec, D
    size_t read = 0, join = 0;   // the first v_readlane_b32, and the SOP2
    // The v_permlanex16_b32 and the VOP2 after it, where the rows it swaps take the source's register.
    size_t swap = 0, swap_join = 0;
    const Operation* operation = nullptr;
    uint32_t saved = 0, mask = 0, source = 0, folded = 0;
    uint32_t low = 0, high = 0, result = 0;
};

bool waits(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP && (in.opcode == 0x00u || in.opcode == 0x0cu);
}

bool is_branch(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode);
}

// One instruction after another, with waits in between.
class Reader {
public:
    Reader(std::span<const Rdna2Inst> ins, size_t at) : ins_(ins), at_(at) {}
    size_t at() const { return at_; }
    bool next(uint32_t word) { return take(1) && ins_[at_].words[0] == word; }
    bool next(uint32_t word, uint32_t second) {
        return take(2) && ins_[at_].words[0] == word && ins_[at_].words[1] == second;
    }
    // The bits outside `free` are `word`; the instruction is ins[at()].
    bool matches(uint32_t word, uint32_t free, uint32_t length) {
        return take(length) && (ins_[at_].words[0] & ~free) == word;
    }

private:
    bool take(uint32_t length) {
        do ++at_;
        while (at_ < ins_.size() && waits(ins_[at_]));
        return at_ < ins_.size() && ins_[at_].len_dwords == length;
    }
    std::span<const Rdna2Inst> ins_;
    size_t at_;
};

// v_cndmask_b32 T, nothing, source, mask
bool selects_lanes(Reader& read, std::span<const Rdna2Inst> ins, Fold& fold) {
    const uint32_t nothing = fold.operation->nothing;
    Reader by_vcc = read;
    if (by_vcc.matches(0x02000000u | nothing, 0x01fffe00u, 1)) {   // the VOP2
        const uint32_t word = ins[by_vcc.at()].words[0];
        fold.folded = word >> 17 & 0xffu;
        fold.source = word >> 9 & 0xffu;
        fold.mask = kVcc;
        read = by_vcc;
        return true;
    }
    if (!read.matches(0xd5010000u, 0xffu, 2)) return false;
    const uint32_t operands = ins[read.at()].words[1];
    if ((operands & ~(0xffu << 9 | 0x7fu << 18)) != (nothing | 256u << 9)) return false;
    fold.folded = ins[read.at()].words[0] & 0xffu;
    fold.source = operands >> 9 & 0xffu;
    fold.mask = operands >> 18 & 0x7fu;
    return true;
}

// The part during which every lane is on, up to EXEC restored.
bool folds_lanes(std::span<const Rdna2Inst> ins, const Width& width, Fold& fold) {
    Reader read(ins, fold.first);
    if (!selects_lanes(read, ins, fold)) return false;
    const uint32_t t = fold.folded;
    const uint32_t joined = fold.operation->vector | t << 17 | t << 9;   // T = _ op T
    for (const uint32_t shift : {1u, 2u, 4u, 8u})
        if (!read.next(joined | 0xfau, 0xff011000u | shift << 8 | t)) return false;
    uint32_t u = t;
    if (width.words == 2) {
        // v_permlanex16_b32 U, T, -1, -1 with BOUND_CTRL
        if (!read.matches(0xd7781000u, 0xffu, 2) ||
            ins[read.at()].words[1] != (256u | t | 193u << 9 | 193u << 18))
            return false;
        u = ins[read.at()].words[0] & 0xffu;
        const size_t swap = read.at();
        if (u == t) return false;
        Reader swapped = read;
        if (!read.next(fold.operation->vector | t << 17 | u << 9 | 256u | t)) {
            if (!swapped.next(joined | 256u | u)) return false;
            read = swapped;
        }
        if (u == fold.source) fold.swap = swap, fold.swap_join = read.at();
    }
    if (fold.source == t || !read.next(width.to_exec | fold.saved)) return false;
    fold.restore = read.at();
    return true;
}

// What the instructions write, as far as it concerns a fold.
class Writes {
public:
    Writes(std::span<const Rdna2Inst> ins, uint32_t wave_size)
        : ins_(ins), program_(build_steps(ins, {.wave_size = wave_size})) {}

    const StepProgram& program() const { return program_; }
    bool writes(size_t at, WordId word) const {
        const Step& step = program_.steps[at];
        return step.unknown ||
               std::ranges::any_of(program_.writes_of(step), [&](const WordWrite& write) {
                   return write.word == word || write.word == kUnknownWord ||
                          (write.last != kNoWord && write.word <= word && word <= write.last);
               });
    }
    // Every bit of it, for the lanes in EXEC.
    bool overwrites(size_t at, WordId word) const {
        return std::ranges::any_of(
            program_.writes_of(program_.steps[at]), [&](const WordWrite& write) {
                return write.word == word && write.last == kNoWord &&
                       (write.rule == WriteRule::LaneComplete || write.rule == WriteRule::Forget);
            });
    }
    bool writes_mask(size_t at, uint32_t mask, uint32_t words) const {
        for (uint32_t i = 0; i < words; ++i)
            if (writes(at, static_cast<WordId>(mask + i))) return true;
        return false;
    }
    // All of it, with no lane that is off in EXEC.
    bool writes_lanes_that_are_on(size_t at, uint32_t mask, uint32_t words) const {
        const Rdna2Inst& in = ins_[at];
        const auto is_exec = [](const auto& operand) {
            return operand.value == static_cast<int>(kExecWord);
        };
        if (in.fmt == Rdna2Format::SOP2)
            return in.opcode == (words == 2 ? 0x0fu : 0x0eu) &&   // s_and
                   in.dst.value == static_cast<int>(mask) &&
                   (is_exec(in.src[0]) || is_exec(in.src[1]));
        const auto written = program_.writes_of(program_.steps[at]);
        return !program_.steps[at].unknown &&
               std::ranges::count_if(written, [&](const WordWrite& write) {
                   return write.rule == WriteRule::LaneMask && write.word >= mask &&
                          write.word < mask + words;
               }) == words;
    }

private:
    std::span<const Rdna2Inst> ins_;
    StepProgram program_;
};

// The instruction that wrote the mask under the EXEC the fold saves, or nothing.
std::optional<size_t> mask_write(std::span<const Rdna2Inst> ins, const Writes& writes,
                                 const Width& width, const Fold& fold) {
    for (size_t at = fold.first; at-- > 0;) {
        if (is_branch(ins[at])) return std::nullopt;
        if (writes.writes_mask(at, fold.mask, width.words)) {
            if (!writes.writes_lanes_that_are_on(at, fold.mask, width.words)) return std::nullopt;
            return at;
        }
        if (writes.writes_mask(at, kExecWord, width.words)) return std::nullopt;
    }
    return std::nullopt;
}

// The two lanes read and joined, while everything the new code needs is still there.
bool joins_halves(std::span<const Rdna2Inst> ins, const Writes& writes, const Width& width,
                  Fold& fold) {
    const auto reads_lane = [&](size_t at, uint32_t lane) {
        return at < ins.size() && ins[at].len_dwords == 2 &&
               (ins[at].words[0] & ~0xffu) == 0xd7600000u &&   // v_readlane_b32
               ins[at].words[1] == (256u | fold.folded | (128u + lane) << 9);
    };
    size_t at = fold.restore + 1;
    for (; at < ins.size() && !reads_lane(at, width.low_lane); ++at)
        if (is_branch(ins[at]) || writes.writes_mask(at, fold.mask, width.words) ||
            writes.writes_mask(at, fold.saved, width.words) ||
            writes.writes_mask(at, kExecWord, width.words) ||
            writes.writes(at, vgpr_word(static_cast<int>(fold.source))) ||
            writes.writes(at, vgpr_word(static_cast<int>(fold.folded))))
            return false;
    if (!reads_lane(at, width.low_lane) || !reads_lane(at + 1, width.high_lane)) return false;
    fold.read = at;
    fold.low = ins[at].words[0] & 0xffu;
    fold.high = ins[at + 1].words[0] & 0xffu;

    for (at += 2; at < ins.size(); ++at) {
        const Rdna2Inst& in = ins[at];
        const uint32_t operands = in.words[0] & 0xffffu;
        if (in.len_dwords == 1 && (in.words[0] & 0xff800000u) == fold.operation->scalar &&
            (operands == (fold.high << 8 | fold.low) || operands == (fold.low << 8 | fold.high))) {
            fold.join = at;
            fold.result = in.words[0] >> 16 & 0x7fu;
            return true;
        }
        const ScalarWords read = scalar_reads(in, writes.program(), writes.program().steps[at]);
        if (is_branch(in) || read.test(fold.low) || read.test(fold.high) ||
            writes.writes(at, static_cast<WordId>(fold.low)) ||
            writes.writes(at, static_cast<WordId>(fold.high)))
            return false;
    }
    return false;
}

// Whether instruction `at` may use `word`: for a result, or to store or export it.
bool may_read(std::span<const Rdna2Inst> ins, const StepProgram& program, size_t at, WordId word) {
    const Step& step = program.steps[at];
    return step.unknown ||
           std::ranges::any_of(program.reads_of(step),
                               [&](const WordRead& read) {
                                   return read.word == word || read.word == kUnknownWord ||
                                          read.whole == word || read.pair_hi == word;
                               }) ||
           std::ranges::any_of(sent_words(ins[at]),
                               [&](WordId sent) { return sent == word || sent == kUnknownWord; });
}

// Whether what VGPR `reg` holds after `at` is overwritten before anyone but the lane reads at
// `lane_reads` and after it uses it. An overwrite counts for the lanes that are on: what the fold leaves
// in the others is a part of its sum, which no program asks for.
bool is_dead_after(std::span<const Rdna2Inst> ins, const Writes& writes, size_t at, uint32_t reg,
                   size_t lane_reads) {
    const WordId word = vgpr_word(static_cast<int>(reg));
    const StepProgram& program = writes.program();
    std::vector<bool> seen(ins.size());
    std::vector<size_t> next{at + 1};
    while (!next.empty()) {
        at = next.back();
        next.pop_back();
        if (at >= ins.size()) return false;   // where this goes on is not known
        if (seen[at]) continue;
        seen[at] = true;
        const bool lane_read = at == lane_reads || at == lane_reads + 1;
        if (!lane_read && may_read(ins, program, at, word)) return false;
        if (writes.overwrites(at, word)) continue;
        const Rdna2ControlFlow control = rdna2_instruction_effects(ins[at]).control;
        if (control == Rdna2ControlFlow::End) continue;
        if (is_branch(ins[at])) {
            const auto target =
                std::ranges::find(ins, scalar_branch_target(ins[at]), &Rdna2Inst::pc);
            next.push_back(static_cast<size_t>(target - ins.begin()));
            if (control == Rdna2ControlFlow::Jump) continue;
        }
        next.push_back(at + 1);
    }
    return true;
}

bool registers_fit(const Width& width, const Fold& fold) {
    const auto is_word = [](uint32_t reg) { return reg <= 105; };
    const auto is_mask = [&](uint32_t reg) { return reg <= kVcc && reg % width.words == 0; };
    const auto holds_saved = [&](uint32_t reg) {
        return reg >= fold.saved && reg < fold.saved + width.words;
    };
    return is_mask(fold.saved) && is_mask(fold.mask) && is_word(fold.low) && is_word(fold.high) &&
           is_word(fold.result) && fold.low != fold.high && !holds_saved(fold.low) &&
           !holds_saved(fold.high);
}

bool entered_midway(std::span<const Rdna2Inst> ins, size_t from, size_t to) {
    return std::ranges::any_of(ins, [&](const Rdna2Inst& in) {
        if (!is_branch(in)) return false;
        const uint32_t target = scalar_branch_target(in);
        return target > ins[from].pc && target <= ins[to].pc;
    });
}

}   // namespace

WaveFolds rewrite_wave_folds(const uint32_t* code, size_t dwords, uint32_t wave_size) {
    WaveFolds out;
    if (wave_size != 32 && wave_size != 64) return out;
    const Width& width = wave_size == 64 ? kWave64 : kWave32;
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code, dwords, ins);
    std::vector<Fold> folds;
    for (size_t at = 0; at < ins.size(); ++at) {
        if ((ins[at].words[0] & ~0x007f0000u) != width.save_all) continue;
        for (const Operation& operation : kOperations) {
            Fold fold{.first = at, .operation = &operation};
            fold.saved = ins[at].words[0] >> 16 & 0x7fu;
            if (folds_lanes(ins, width, fold)) folds.push_back(fold);
        }
    }
    if (folds.empty() || std::ranges::any_of(ins, rdna2_escapes_decoded_effects)) return out;

    const Writes writes(ins, wave_size);
    const ValueUses uses(ins, {.wave_size = wave_size}, Use::AnyRead);
    for (Fold& fold : folds) {
        if (!joins_halves(ins, writes, width, fold) || !registers_fit(width, fold)) continue;
        // Either EXEC itself, which the fold just saved, or what was chosen from it.
        const std::optional<size_t> from = fold.mask == fold.saved
                                               ? std::optional(fold.first)
                                               : mask_write(ins, writes, width, fold);
        if (!from || entered_midway(ins, *from, fold.join)) continue;
        // The rows are then not swapped, so that the source is still there.
        if (fold.swap && (!is_dead_after(ins, writes, fold.swap_join, fold.source, fold.read) ||
                          !is_dead_after(ins, writes, fold.swap_join, fold.folded, fold.read)))
            continue;
        const ScalarWords& read = uses.live_after(static_cast<uint32_t>(fold.join));
        if ((fold.operation->op == WaveFoldOp::Min && read.test(kSccWord)) ||
            (fold.low != fold.result && read.test(fold.low)) ||
            (fold.high != fold.result && read.test(fold.high)))
            continue;
        if (out.code.empty()) out.code.assign(code, code + dwords);
        const uint32_t pc = ins[fold.read].pc;
        out.code[pc] = width.to_exec | fold.mask;
        out.code[pc + 1] = 0x7e000500u | fold.low << 17 | fold.source;
        out.code[pc + 2] = width.to_exec | fold.saved;
        out.code[pc + 3] = kNop;
        out.code[ins[fold.join].pc] =
            fold.operation->scalar | fold.result << 16 | fold.low << 8 | fold.low;
        out.pcs.emplace(pc + 1, fold.operation->op);
        if (fold.swap) {
            const uint32_t swap = ins[fold.swap].pc;
            out.code[swap] = out.code[swap + 1] = out.code[ins[fold.swap_join].pc] = kNop;
        }
    }
    return out;
}
}   // namespace prosper::gpu
