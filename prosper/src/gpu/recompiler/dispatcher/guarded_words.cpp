// guarded_words.cpp -- the transfer, edge and join of dispatcher/guarded_words.hpp.
#include "gpu/recompiler/dispatcher/guarded_words.hpp"

#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <iterator>

namespace prosper::gpu::dispatcher {
namespace {

constexpr int kLastOrdinary = 105, kLastVcc = 107;

bool scalar_register(const Operand& operand) {
    return operand.kind == OperandKind::SGPR ||
           (operand.kind == OperandKind::Special && operand.value >= 106 &&
            operand.value <= kLastVcc);
}

bool immediate(const Operand& operand) {
    return operand.kind == OperandKind::InlineInt || operand.kind == OperandKind::InlineFloat ||
           operand.kind == OperandKind::Literal;
}

// `s_cmp_{eq,lg}_{i,u}32 reg, 0`, in either order.
std::optional<GuardedWords::Test> zero_compare(const Rdna2Inst& in, const GuardWordFacts& facts) {
    if (in.fmt != Rdna2Format::SOPC || in.opcode > 7 || (in.opcode & 7u) % 6u > 1u) return {};
    for (int side : {0, 1}) {
        const Operand &reg = in.src[side], &zero = in.src[1 - side];
        if (reg.kind == OperandKind::SGPR && reg.value <= kLastOrdinary &&
            zero.kind == OperandKind::InlineInt && zero.value == 0 && facts.genuine(reg.value))
            return GuardedWords::Test{reg.value, (in.opcode & 1u) != 0};
    }
    return {};
}

bool leaves_scc(const Rdna2Inst& in) {
    switch (in.fmt) {
        case Rdna2Format::SOP2:
            return in.opcode == kSop2OpcodeCselectB32 || in.opcode == kSop2OpcodeCselectB64 ||
                   in.opcode == kSop2OpcodeBfmB32 || in.opcode == kSop2OpcodeBfmB64;
        case Rdna2Format::SOP1: return sop1_opcode_leaves_scc_unmodified(in.opcode);
        case Rdna2Format::SOPC:
        case Rdna2Format::SOPK: return false;
        default: return true;
    }
}

// A one-word result computed from one-word sources and nothing else.
bool plain_word_operation(const Rdna2Inst& in) {
    if (in.dst.kind != OperandKind::SGPR || in.dst.value > kLastVcc || scalar_reads_scc(in) ||
        scalar_implicit_destination_read_width(in))
        return false;
    if (in.fmt == Rdna2Format::SOP1) return in.opcode == kSop1OpcodeMovB32;
    if (in.fmt != Rdna2Format::SOP2) return false;
    return scalar_alu_source_words(in, 0) == 1 && scalar_alu_source_words(in, 1) == 1;
}

std::set<int> meet(const std::set<int>& x, const std::set<int>& y) {
    std::set<int> out;
    std::set_intersection(x.begin(), x.end(), y.begin(), y.end(), std::inserter(out, out.end()));
    return out;
}

bool selects_defined_word(const GuardedWords& guards, const Rdna2Inst& in,
                          const GuardWordFacts& facts) {
    if (in.fmt != Rdna2Format::SOP2 || in.opcode != kSop2OpcodeCselectB32 || !facts.definite_scc ||
        !guards.test || in.dst.kind != OperandKind::SGPR || in.dst.value > kLastOrdinary)
        return false;
    bool excused = false;
    for (int source : {0, 1}) {
        const Operand& operand = in.src[source];
        if (immediate(operand)) continue;
        if (!scalar_register(operand)) return false;
        if (facts.genuine(operand.value)) continue;
        // SCC selects source 0. The word is read only where the tested register is not zero.
        const auto guard = guards.zero_when_missing.find(operand.value);
        if ((source == 0) != guards.test->set_when_nonzero || !facts.stored(operand.value) ||
            guard == guards.zero_when_missing.end() || !guard->second.contains(guards.test->reg))
            return false;
        excused = true;
    }
    return excused;
}

}   // namespace

GuardStep plan_guard_step(const GuardedWords& guards, const Rdna2Inst& in,
                          const GuardWordFacts& facts) {
    GuardStep step;
    step.selects_defined = selects_defined_word(guards, in, facts);
    step.test = zero_compare(in, facts);
    if (!step.test && leaves_scc(in)) step.test = guards.test;
    if (guards.zero_when_missing.empty() || !plain_word_operation(in)) return step;
    bool first = true;
    for (uint32_t source = 0; source < in.n_src; ++source) {
        const Operand& operand = in.src[source];
        if (immediate(operand)) continue;
        if (!scalar_register(operand)) return step;
        if (facts.genuine(operand.value)) continue;
        const auto guard = guards.zero_when_missing.find(operand.value);
        if (!facts.stored(operand.value) || guard == guards.zero_when_missing.end()) {
            step.result.clear();
            return step;
        }
        step.result = first ? guard->second : meet(step.result, guard->second);
        first = false;
    }
    return step;
}

void apply_guard_step(GuardedWords& guards, const Rdna2Inst& in, const GuardStep& step,
                      const std::vector<std::pair<int, uint32_t>>& writes,
                      const GuardWordFacts& written) {
    guards.test = step.test;
    std::set<int> result = step.result;
    for (const auto& [base, width] : writes)
        for (int word = base; word < base + static_cast<int>(width); ++word) {
            guards.zero_when_missing.erase(word);
            guards.zero.erase(word);
            result.erase(word);
            std::erase_if(guards.zero_when_missing, [&](auto& guard) {
                guard.second.erase(word);
                return guard.second.empty();
            });
            if (guards.test && guards.test->reg == word) guards.test.reset();
        }
    if (!result.empty() && written.stored(in.dst.value) && !written.genuine(in.dst.value))
        guards.zero_when_missing[in.dst.value] = std::move(result);
    // The result of a one-word logical operation is what its SCC tests.
    if (in.fmt == Rdna2Format::SOP2 && in.dst.kind == OperandKind::SGPR &&
        in.dst.value <= kLastOrdinary && written.genuine(in.dst.value) &&
        (in.opcode == kSop2OpcodeAndB32 || in.opcode == kSop2OpcodeOrB32 ||
         in.opcode == kSop2OpcodeXorB32))
        guards.test = GuardedWords::Test{in.dst.value, true};
}

GuardedWords guards_on_edge(const GuardedWords& guards, const Rdna2Inst* terminator,
                            uint32_t successor) {
    GuardedWords out = guards;
    out.test.reset();
    if (!guards.test || !terminator || terminator->fmt != Rdna2Format::SOPP ||
        (terminator->opcode != 0x04 && terminator->opcode != 0x05))
        return out;
    const auto next = static_cast<int64_t>(terminator->pc) + terminator->len_dwords;
    const int64_t target = next + terminator->simm16;
    if (target == next) return out;
    const bool taken = successor == target;
    const bool scc_set = taken == (terminator->opcode == 0x05);
    if (scc_set != guards.test->set_when_nonzero) out.zero.insert(guards.test->reg);
    return out;
}

GuardedWords join_guards(const GuardJoinSide& left, const GuardJoinSide& right,
                         const std::function<bool(int)>& admissible, std::set<int>& keep) {
    GuardedWords out;
    out.zero = meet(left.guards.zero, right.guards.zero);
    for (int word = 0; word <= kLastVcc; ++word) {
        const bool in_left = left.stored(word), in_right = right.stored(word);
        if ((!in_left && !in_right) || !admissible(word)) continue;
        std::optional<std::set<int>> guard;
        for (const auto* side : {&left, &right}) {
            if (side->genuine(word)) continue;
            std::set<int> zero = side->guards.zero;
            if (const auto known = side->guards.zero_when_missing.find(word);
                known != side->guards.zero_when_missing.end())
                zero.insert(known->second.begin(), known->second.end());
            guard = guard ? meet(*guard, zero) : std::move(zero);
        }
        if (!guard || guard->empty()) continue;
        out.zero_when_missing[word] = std::move(*guard);
        if (in_left != in_right) keep.insert(word);
    }
    return out;
}

}   // namespace prosper::gpu::dispatcher
