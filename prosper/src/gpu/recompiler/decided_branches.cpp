// decided_branches.cpp -- see decided_branches.hpp.
#include "gpu/recompiler/decided_branches.hpp"

#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <map>
#include <optional>
#include <set>
#include <utility>

namespace prosper::gpu {
namespace {

using ir::cfg::Terminator;

// What a compare asks of its operands. Its answer is the same wherever they hold the same words.
struct Question {
    enum class Kind : uint8_t { Equal32, Equal64, LessSigned, LessUnsigned, CommonBits };
    // An operand as encoded, with the literal dword above it.
    using Word = uint64_t;
    Kind kind = Kind::Equal32;
    Word a = 0, b = 0;
    auto operator<=>(const Question&) const = default;

    uint32_t words() const { return kind == Kind::Equal64 ? 2 : 1; }
    bool reads(int base, uint32_t width) const {
        return std::ranges::any_of(std::array{a, b}, [&](Word operand) {
            const int reg = static_cast<int>(operand & 0xffu);
            return reg <= kVccHi && reg < base + static_cast<int>(width) &&
                   base < reg + static_cast<int>(words());
        });
    }
    static constexpr int kVccHi = 107;
};

// SCC as the answer to a question, or to its opposite.
struct Asked {
    Question question;
    bool opposite = false;
    bool operator==(const Asked&) const = default;
};

// Only words that nothing changes behind the back of for_each_scalar_write: SGPRs, VCC, constants.
bool plain_operand(uint32_t code) {
    return code <= Question::kVccHi || (code >= 128 && code <= 248) || code == 255;
}

std::optional<Asked> asked_by(const Rdna2Inst& in) {
    const uint32_t word = in.words[0];
    const uint32_t a = word & 0xffu, b = (word >> 8) & 0xffu;
    if (!plain_operand(a) || !plain_operand(b)) return std::nullopt;
    const auto operand = [&](uint32_t code) {
        return Question::Word{code} |
               (code == 255 ? Question::Word{in.literal} << 32 : Question::Word{0});
    };
    using Kind = Question::Kind;
    const auto same = [&](Kind kind, bool opposite) {
        const auto [low, high] = std::minmax({operand(a), operand(b)});
        return Asked{{kind, low, high}, opposite};
    };
    const auto less = [&](Kind kind, bool swapped, bool opposite) {
        return Asked{swapped ? Question{kind, operand(b), operand(a)}
                             : Question{kind, operand(a), operand(b)},
                     opposite};
    };
    if (in.fmt == Rdna2Format::SOP2)
        return in.opcode == 0x0e ? std::optional(same(Kind::CommonBits, false)) : std::nullopt;
    if (in.fmt != Rdna2Format::SOPC) return std::nullopt;
    if (in.opcode == 0x12 || in.opcode == 0x13) return same(Kind::Equal64, in.opcode == 0x13);
    if (in.opcode > 0x0b) return std::nullopt;
    const Kind order = in.opcode < 6 ? Kind::LessSigned : Kind::LessUnsigned;
    switch (in.opcode % 6) {
        case 0: return same(Kind::Equal32, false);
        case 1: return same(Kind::Equal32, true);
        case 2: return less(order, true, false);   // a > b
        case 3: return less(order, false, true);   // a >= b
        case 4: return less(order, false, false);   // a < b
        default: return less(order, true, true);   // a <= b
    }
}

struct State {
    std::map<Question, bool> answered;
    std::optional<Asked> scc;
    std::optional<bool> scc_is;

    // What holds on both ways. Whether anything went.
    bool meet(const State& other) {
        const State before = *this;
        std::erase_if(answered, [&](const auto& known) {
            const auto found = other.answered.find(known.first);
            return found == other.answered.end() || found->second != known.second;
        });
        if (scc != other.scc) scc.reset();
        if (scc_is != other.scc_is) scc_is.reset();
        return answered != before.answered || scc != before.scc || scc_is != before.scc_is;
    }
    void overwrite(int base, uint32_t width) {
        std::erase_if(answered, [&](const auto& known) { return known.first.reads(base, width); });
        if (scc && scc->question.reads(base, width)) scc.reset();
    }
    void learn_scc(bool value) {
        scc_is = value;
        if (scc) answered.insert_or_assign(scc->question, value != scc->opposite);
    }
};

bool writes_scc(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::SOPC) return true;
    if (in.fmt != Rdna2Format::SOP1 && in.fmt != Rdna2Format::SOP2 && in.fmt != Rdna2Format::SOPK)
        return false;
    const auto& row = rdna2_instruction_effects(in);
    return !row.known() || (row.implicit_writes & kRdna2ImplicitScc) != 0;
}

void step(const Rdna2Inst& in, State& state) {
    if (in.fmt == Rdna2Format::Unknown || rdna2_escapes_decoded_effects(in) ||
        rdna2_instruction_effects(in).m0_relative != Rdna2M0Relative::None) {
        state = {};
        return;
    }
    const auto question = asked_by(in);   // of the words from before
    std::optional<bool> answer;
    if (question)
        if (const auto known = state.answered.find(question->question);
            known != state.answered.end())
            answer = known->second != question->opposite;
    if (writes_scc(in)) {
        state.scc = question;
        state.scc_is = answer;
    }
    for_each_scalar_write(in, [&](int base, uint32_t width) { state.overwrite(base, width); });
    if (writes_vcc_as_mask(in)) state.overwrite(106, 2);
}

}   // namespace

std::vector<uint32_t> with_decided_branches(const uint32_t* code, size_t dwords) {
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code, dwords, ins);
    if (ins.empty()) return {};
    const auto cfg = ir::cfg::build_guest_cfg(ins, {});
    std::vector<std::optional<State>> entry(cfg.blocks.size());
    std::vector<uint32_t> order(cfg.blocks.size(), UINT32_MAX);
    for (uint32_t i = 0; i < cfg.rpo.size(); ++i) order[cfg.rpo[i]] = i;
    const auto on_scc = [](const ir::cfg::GuestBlock& block) {
        return block.term == Terminator::CondScc0 || block.term == Terminator::CondScc1;
    };
    const auto state_at_end = [&](uint32_t block) {
        State state = *entry[block];
        for (uint32_t i = cfg.blocks[block].first; i <= cfg.blocks[block].last; ++i)
            step(ins[i], state);
        return state;
    };
    entry[0].emplace();
    // CONFIDENCE: HIGH -- facts only ever leave a block's entry, and a way that a branch cannot take
    // is followed as soon as the fact that ruled it out has left.
    std::set<uint32_t> pending{0};
    while (!pending.empty()) {
        const uint32_t at = cfg.rpo[*pending.begin()];
        pending.erase(pending.begin());
        const ir::cfg::GuestBlock& block = cfg.blocks[at];
        const State state = state_at_end(at);
        for (const uint32_t way : {0u, 1u}) {
            const uint32_t next = block.succ[way];
            if (next == ir::cfg::kNone) continue;
            State along = state;
            if (on_scc(block)) {
                const bool scc = (way == 1) == (block.term == Terminator::CondScc1);
                if (state.scc_is && *state.scc_is != scc) continue;
                along.learn_scc(scc);
            }
            std::optional<State>& known = entry[next];
            const bool changed = !known || known->meet(along);
            if (!known) known = std::move(along);
            if (changed) pending.insert(order[next]);
        }
    }
    std::vector<uint32_t> out;
    for (uint32_t at = 0; at < cfg.blocks.size(); ++at) {
        const ir::cfg::GuestBlock& block = cfg.blocks[at];
        if (!entry[at] || !on_scc(block)) continue;
        const State state = state_at_end(at);
        if (!state.scc_is) continue;
        if (out.empty()) out.assign(code, code + dwords);
        const bool taken = *state.scc_is == (block.term == Terminator::CondScc1);
        uint32_t& word = out[ins[block.last].pc];
        word = taken ? 0xbf820000u | (word & 0xffffu) : 0xbf800000u;   // S_BRANCH, S_NOP
    }
    return out;
}

}   // namespace prosper::gpu
