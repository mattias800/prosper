#include "gpu/recompiler/far_jump.hpp"

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/sopp_cfg.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>

namespace prosper::gpu {
namespace {

constexpr uint32_t kGetpc = 0x1f, kAdd = 0x00, kAddc = 0x04;
constexpr int kVcc = 106, kNull = 125;

bool scalar(const Operand& operand) {
    return operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special;
}
bool names(const Operand& operand, int reg) {
    return scalar(operand) && operand.value == reg;
}

std::optional<uint32_t> constant(const Rdna2Inst& in, const Operand& operand) {
    if (operand.kind == OperandKind::Literal) return in.literal;
    if (operand.kind == OperandKind::InlineInt) return static_cast<uint32_t>(operand.value);
    return std::nullopt;
}

// `reg` += constant, at whichever side the constant is.
std::optional<uint32_t> adds_to(const Rdna2Inst& in, uint32_t opcode, int reg) {
    if (in.fmt != Rdna2Format::SOP2 || in.opcode != opcode || !names(in.dst, reg))
        return std::nullopt;
    if (names(in.src[0], reg)) return constant(in, in.src[1]);
    if (names(in.src[1], reg)) return constant(in, in.src[0]);
    return std::nullopt;
}

struct FarJump {
    size_t at = 0;   // the s_getpc; the other three follow it
    int pair = 0;
    size_t target = 0;
};

std::optional<size_t> instruction_at(std::span<const Rdna2Inst> ins, int64_t pc) {
    const auto found = std::ranges::lower_bound(
        ins, pc, {}, [](const Rdna2Inst& in) { return static_cast<int64_t>(in.pc); });
    if (found == ins.end() || static_cast<int64_t>(found->pc) != pc) return std::nullopt;
    return static_cast<size_t>(found - ins.begin());
}

std::optional<FarJump> far_jump_at(std::span<const Rdna2Inst> ins, size_t at) {
    if (at + 4 > ins.size()) return std::nullopt;
    const Rdna2Inst& getpc = ins[at];
    const Rdna2Inst& jump = ins[at + 3];
    if (getpc.fmt != Rdna2Format::SOP1 || getpc.opcode != kGetpc || !scalar(getpc.dst))
        return std::nullopt;
    const int pair = getpc.dst.value;
    const bool jumps = jump.fmt == Rdna2Format::SOP1 && names(jump.src[0], pair) &&
                       (jump.opcode == kSop1OpcodeSetpcB64 ||
                        (jump.opcode == kSop1OpcodeSwappcB64 && names(jump.dst, kNull)));
    const auto low = adds_to(ins[at + 1], kAdd, pair);
    const auto high = adds_to(ins[at + 2], kAddc, pair + 1);
    if (!jumps || !low || !high) return std::nullopt;
    const auto bytes = static_cast<int64_t>(uint64_t{*high} << 32u | *low);
    if (bytes % 4 != 0) return std::nullopt;
    const auto target = instruction_at(ins, int64_t{getpc.pc} + getpc.len_dwords + bytes / 4);
    if (!target) return std::nullopt;
    return FarJump{at, pair, *target};
}

// What the jump leaves behind, as bits: the two words of the address, and the carry of the addition.
constexpr uint32_t kCarry = 4, kLeft = 7;
constexpr int kScc = 253;

// What an instruction does with these: what it reads, as far as can be told, and what it overwrites
// afterwards.
struct Touch {
    uint32_t reads = 0;
    uint32_t kills = 0;
};
Touch touch(const Rdna2Inst& in, int pair) {
    const auto reaches = [&](const Operand& operand) {
        // No scalar operand is longer than sixteen registers.
        return scalar(operand) && operand.value > pair - 16 && operand.value <= pair + 1;
    };
    const auto words_of = [&](int base, uint32_t dwords) {
        uint32_t words = 0;
        for (int word = 0; word < 2; ++word)
            if (pair + word >= base && pair + word < base + static_cast<int>(dwords))
                words |= 1u << static_cast<uint32_t>(word);
        return words;
    };
    const Rdna2InstructionEffects& effects = rdna2_instruction_effects(in);
    Touch out;
    if (effects.status == Rdna2EffectsStatus::Unknown ||
        effects.m0_relative != Rdna2M0Relative::None ||
        effects.control == Rdna2ControlFlow::Indirect ||
        effects.control == Rdna2ControlFlow::IndirectCall ||
        effects.control == Rdna2ControlFlow::Call) {
        out.reads = kLeft;
        return out;
    }
    if (effects.implicit_reads & kRdna2ImplicitScc) out.reads = kCarry;
    if (effects.implicit_writes & kRdna2ImplicitScc) out.kills = kCarry;
    if ((effects.status != Rdna2EffectsStatus::Valu && reaches(in.sdst)) ||
        (pair == kVcc && (effects.implicit_reads & kRdna2ImplicitVcc)))
        out.reads |= 3;
    for (size_t i = 0; i < std::size(in.src); ++i) {
        if (names(in.src[i], kScc)) out.reads |= kCarry;
        if (!reaches(in.src[i])) continue;
        const uint32_t dwords = i < std::size(effects.ssrc_dwords) ? effects.ssrc_dwords[i] : 0u;
        out.reads |= words_of(in.src[i].value, dwords ? dwords : 16u);   // 0: not described
    }
    if (effects.status == Rdna2EffectsStatus::Valu) {
        // A lane mask is taken as both words. In Wave32 it is the low one alone, and no such program
        // means the address by the other.
        switch (effects.scalar_result.destination) {
            case Rdna2ScalarDestination::Dst:
                out.kills |= words_of(in.dst.value, effects.scalar_result.dwords);
                break;
            case Rdna2ScalarDestination::Sdst:
                out.kills |= words_of(in.sdst.value, effects.scalar_result.dwords);
                break;
            case Rdna2ScalarDestination::Vcc:
                out.kills |= words_of(kVcc, effects.scalar_result.dwords);
                break;
            case Rdna2ScalarDestination::Exec:
            case Rdna2ScalarDestination::None: break;
        }
        return out;
    }
    if (!reaches(in.dst)) return out;
    // S_ADDK, S_CMOV, S_BITSET and the like also take what was there.
    const bool modifies =
        (in.fmt == Rdna2Format::SOPK && in.opcode != kSopkOpcodeMovkI32) ||
        (in.fmt == Rdna2Format::SOP1 &&
         (in.opcode == kSop1OpcodeCmovB32 || in.opcode == kSop1OpcodeCmovB64 ||
          (in.opcode >= kSop1OpcodeBitset0B32 && in.opcode <= kSop1OpcodeBitset1B64)));
    if (effects.sdst_dwords && !modifies)
        out.kills |= words_of(in.dst.value, effects.sdst_dwords);
    else
        out.reads |= 3;   // a source in the place of a destination, or something not described
    return out;
}

// Whether any path from `from` reads the address or the carry before it is overwritten.
bool left_behind_read_from(std::span<const Rdna2Inst> ins, std::span<const FarJump> jumps,
                           size_t from, int pair) {
    std::vector<uint8_t> seen(ins.size());   // bit n: was here with the words of mask n
    std::vector<std::pair<size_t, uint32_t>> open{{from, kLeft}};
    const auto go = [&](size_t to, uint32_t left) {
        if (to < ins.size() && !(seen[to] & 1u << left)) open.emplace_back(to, left);
    };
    while (!open.empty()) {
        const auto [at, held] = open.back();
        open.pop_back();
        if (seen[at] & 1u << held) continue;
        seen[at] |= static_cast<uint8_t>(1u << held);
        const auto jump = std::ranges::find(jumps, at, &FarJump::at);
        if (jump != jumps.end()) {
            if (jump->pair + 1 < pair || jump->pair > pair + 1)
                go(jump->target, held & ~kCarry);
            else if (jump->pair != pair)
                return true;
            continue;   // one that makes its own address in the pair ends this one
        }
        const Rdna2Inst& in = ins[at];
        if (in.is_end) continue;
        const Touch touched = touch(in, pair);
        if (touched.reads & held) return true;
        const uint32_t left = held & ~touched.kills;
        if (!left) continue;
        if (sopp_is_branch(in)) {
            const auto target = instruction_at(ins, sopp_branch_target(in));
            if (!target) return true;
            go(*target, left);
            if (sopp_is_unconditional_branch(in)) continue;
        }
        go(at + 1, left);
    }
    return false;
}

void make_sopp(Rdna2Inst& in, uint32_t opcode, int32_t distance) {
    Rdna2Inst out;
    out.fmt = Rdna2Format::SOPP;
    out.pc = in.pc;
    out.len_dwords = in.len_dwords;
    out.opcode = opcode;
    out.simm16 = distance;
    out.words[0] = 0xbf800000u | opcode << 16u | (static_cast<uint32_t>(distance) & 0xffffu);
    in = out;
}

}   // namespace

void resolve_far_jumps(std::vector<Rdna2Inst>& all, size_t first) {
    const std::span<Rdna2Inst> ins = std::span(all).subspan(std::min(first, all.size()));
    std::vector<FarJump> jumps;
    for (size_t at = 0; at < ins.size(); ++at)
        if (const auto jump = far_jump_at(ins, at)) jumps.push_back(*jump);
    if (jumps.empty()) return;
    const auto entered = [&](const FarJump& jump) {
        const auto inside = [&](size_t target) {
            return target > jump.at && target <= jump.at + 3;
        };
        return std::ranges::any_of(jumps, inside, &FarJump::target) ||
               std::ranges::any_of(ins, [&](const Rdna2Inst& in) {
                   if (!sopp_is_branch(in)) return false;
                   const auto target = instruction_at(ins, sopp_branch_target(in));
                   return target && inside(*target);
               });
    };
    std::erase_if(jumps, entered);
    std::vector<FarJump> dead;
    for (const FarJump& jump : jumps)
        if (!left_behind_read_from(ins, jumps, jump.target, jump.pair)) dead.push_back(jump);
    for (const FarJump& jump : dead) {
        const int64_t distance = int64_t{ins[jump.target].pc} -
                                 (int64_t{ins[jump.at + 3].pc} + ins[jump.at + 3].len_dwords);
        for (size_t i = 0; i < 3; ++i) make_sopp(ins[jump.at + i], 0x00, 0);
        make_sopp(ins[jump.at + 3], 0x02, static_cast<int32_t>(distance));
    }
}

}   // namespace prosper::gpu
