// fragment_wave_minimum.cpp -- see fragment_wave_minimum.hpp.
#include "gpu/recompiler/fragment_wave_minimum.hpp"

#include "gpu/recompiler/ir/analysis/value_uses.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <algorithm>
#include <optional>
#include <span>

namespace prosper::gpu {
namespace {

constexpr uint32_t kNop = 0xbf800000u;
constexpr uint32_t kExec = 126;

struct Fold {
    size_t first = 0, last = 0;   // s_orn2_saveexec_b64 and s_min_u32
    uint32_t low_pc = 0;   // the v_readlane_b32 of lane 31
    uint32_t saved = 0, mask = 0, source = 0, result = 0, low = 0, high = 0;
};

bool waits(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP && (in.opcode == 0x00u || in.opcode == 0x0cu);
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

std::optional<Fold> fold_at(std::span<const Rdna2Inst> ins, size_t at) {
    const uint32_t start = ins[at].words[0];
    if ((start & ~0x007f0000u) != 0xbe80287eu) return std::nullopt;   // s_orn2_saveexec_b64 D, exec
    Fold fold;
    fold.first = at;
    fold.saved = start >> 16 & 0x7fu;
    Reader read(ins, at);
    // v_cndmask_b32_e64 T, -1, source, mask
    if (!read.matches(0xd5010000u, 0xffu, 2)) return std::nullopt;
    const uint32_t t = ins[read.at()].words[0] & 0xffu, operands = ins[read.at()].words[1];
    if ((operands & ~(0xffu << 9 | 0x7fu << 18)) != (193u | 256u << 9)) return std::nullopt;
    fold.source = operands >> 9 & 0xffu;
    fold.mask = operands >> 18 & 0x7fu;
    const uint32_t min_t = 0x26000000u | t << 17 | t << 9;   // v_min_u32 T, _, T
    for (const uint32_t shift : {1u, 2u, 4u, 8u})
        if (!read.next(min_t | 0xfau, 0xff011000u | shift << 8 | t)) return std::nullopt;
    // v_permlanex16_b32 U, T, -1, -1 with BOUND_CTRL; every lane is on here
    if (!read.matches(0xd7781000u, 0xffu, 2) ||
        ins[read.at()].words[1] != (256u | t | 193u << 9 | 193u << 18))
        return std::nullopt;
    const uint32_t u = ins[read.at()].words[0] & 0xffu;
    if (u == t || fold.source == t || fold.source == u) return std::nullopt;
    Reader swapped = read;
    if (!read.next(0x26000000u | t << 17 | u << 9 | 256u | t)) {
        if (!swapped.next(min_t | 256u | u)) return std::nullopt;
        read = swapped;
    }
    if (!read.next(0xbefe0400u | fold.saved)) return std::nullopt;   // s_mov_b64 exec, D
    // v_readlane_b32 of lanes 31 and 63
    if (!read.matches(0xd7600000u, 0xffu, 2) || ins[read.at()].words[1] != (256u | t | 159u << 9))
        return std::nullopt;
    fold.low = ins[read.at()].words[0] & 0xffu;
    fold.low_pc = ins[read.at()].pc;
    const uint32_t high_pc = fold.low_pc + 2;
    if (!read.matches(0xd7600000u, 0xffu, 2) || ins[read.at()].words[1] != (256u | t | 191u << 9))
        return std::nullopt;
    if (ins[read.at()].pc != high_pc) return std::nullopt;   // the two take the new code
    fold.high = ins[read.at()].words[0] & 0xffu;
    if (!read.matches(0x83800000u | fold.high << 8 | fold.low, 0x007f0000u, 1))
        return std::nullopt;   // s_min_u32 result, low, high
    fold.last = read.at();
    fold.result = ins[fold.last].words[0] >> 16 & 0x7fu;
    const auto is_word = [](uint32_t reg) { return reg <= 105; };
    const bool saved_apart =
        fold.saved <= 106 && !(fold.saved & 1u) && fold.mask != fold.saved && !(fold.mask & 1u);
    const auto holds_saved = [&](uint32_t reg) { return (reg & ~1u) == fold.saved; };
    if (!saved_apart || !is_word(fold.mask) || !is_word(fold.low) || !is_word(fold.high) ||
        !is_word(fold.result) || fold.low == fold.high || holds_saved(fold.low) ||
        holds_saved(fold.high) || holds_saved(fold.result))
        return std::nullopt;
    return fold;
}

// Whether the last write of the mask, just before, is `EXEC and something` for this EXEC.
bool mask_is_within_exec(std::span<const Rdna2Inst> ins, const Fold& fold) {
    for (size_t at = fold.first; at-- > 0;) {
        const Rdna2Inst& in = ins[at];
        if (in.fmt == Rdna2Format::SOP2 && in.opcode == 0x0fu &&
            in.dst.value == static_cast<int>(fold.mask))
            return in.src[0].value == static_cast<int>(kExec) ||
                   in.src[1].value == static_cast<int>(kExec);
        // Anything else that could write a scalar pair or EXEC, or where another path joins.
        if (!waits(in) && in.fmt != Rdna2Format::VOP2 && in.fmt != Rdna2Format::MUBUF) return false;
        if (rdna2_instruction_effects(in).implicit_writes) return false;
    }
    return false;
}

bool is_branch(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode);
}

bool entered_midway(std::span<const Rdna2Inst> ins, size_t from, const Fold& fold) {
    return std::ranges::any_of(ins, [&](const Rdna2Inst& in) {
        if (!is_branch(in)) return false;
        const uint32_t target = scalar_branch_target(in);
        return target > ins[from].pc && target <= ins[fold.last].pc;
    });
}

}   // namespace

WaveMinimums rewrite_wave_minimums(const uint32_t* code, size_t dwords) {
    WaveMinimums out;
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code, dwords, ins);
    std::vector<Fold> folds;
    for (size_t at = 0; at < ins.size(); ++at)
        if (const auto fold = fold_at(ins, at)) folds.push_back(*fold);
    if (folds.empty() || std::ranges::any_of(ins, rdna2_escapes_decoded_effects)) return out;

    using namespace ir::analysis;
    const ValueUses uses(ins, {.wave_size = 64}, Use::AnyRead);
    for (const Fold& fold : folds) {
        size_t mask_write = fold.first;
        while (mask_write > 0 && ins[mask_write].fmt != Rdna2Format::SOP2) --mask_write;
        if (!mask_is_within_exec(ins, fold) || entered_midway(ins, mask_write, fold)) continue;
        const ScalarWords& read = uses.live_after(static_cast<uint32_t>(fold.last));
        if (read.test(kSccWord) || (fold.low != fold.result && read.test(fold.low)) ||
            (fold.high != fold.result && read.test(fold.high)))
            continue;
        if (out.code.empty()) out.code.assign(code, code + dwords);
        const auto at = out.code.begin() + fold.low_pc;
        at[0] = 0xbefe0400u | fold.mask;
        at[1] = 0x7e000500u | fold.result << 17 | fold.source;
        at[2] = 0xbefe0400u | fold.saved;
        at[3] = kNop;
        out.code[ins[fold.last].pc] = kNop;
        out.pcs.insert(fold.low_pc + 1);
    }
    return out;
}
}   // namespace prosper::gpu
