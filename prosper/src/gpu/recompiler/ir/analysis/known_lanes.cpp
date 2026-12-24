// known_lanes.cpp -- see known_lanes.hpp.
#include "gpu/recompiler/ir/analysis/known_lanes.hpp"

#include "gpu/recompiler/ir/analysis/state_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <optional>

namespace prosper::gpu::ir::analysis {
namespace {

using cfg::ExecValue;
using cfg::kNone;

constexpr uint32_t kFf1I32B32 = 0x13;

bool is_exec(const Operand& operand) {
    return (operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special) &&
           operand.value == kExecWord;
}

KnownLanes inverted(KnownLanes of) {
    return {of.off, of.on};
}
KnownLanes both(KnownLanes a, KnownLanes b) {
    return {a.on & b.on, a.off | b.off};
}
KnownLanes either(KnownLanes a, KnownLanes b) {
    return {a.on | b.on, a.off & b.off};
}

// The operation of a 64-bit mask instruction, in Wave32 of its 32-bit form.
// CONFIDENCE: HIGH -- ISA 70648 12.1 and 12.3: each 64-bit SOP2 opcode is its 32-bit form's plus
// one; the saveexec forms combine S0 with EXEC.
struct Operation {
    enum class Kind : uint8_t { None, Copy, And, Or, AndNot, NotAnd } kind = Kind::None;
    bool with_exec = false;   // the second operand is the old EXEC
};
Operation operation_of(const Rdna2Inst& in, bool wave32) {
    using Kind = Operation::Kind;
    if (in.fmt == Rdna2Format::SOP2) switch (in.opcode + (wave32 ? 1u : 0u)) {
            case 0x0f: return {Kind::And};
            case 0x11: return {Kind::Or};
            case 0x15: return {Kind::AndNot};
            default: return {};
        }
    if (in.fmt == Rdna2Format::SOP1) switch (in.opcode) {
            case kSop1OpcodeMovB32: return {wave32 ? Kind::Copy : Kind::None};
            case kSop1OpcodeMovB64: return {wave32 ? Kind::None : Kind::Copy};
            case 0x24: return {wave32 ? Kind::None : Kind::And, true};
            case 0x27: return {wave32 ? Kind::None : Kind::AndNot, true};
            case 0x37: return {wave32 ? Kind::None : Kind::NotAnd, true};
            case 0x3c: return {wave32 ? Kind::And : Kind::None, true};
            case 0x3f: return {wave32 ? Kind::AndNot : Kind::None, true};
            case 0x44: return {wave32 ? Kind::NotAnd : Kind::None, true};
            default: return {};
        }
    return {};
}

// CONFIDENCE: HIGH -- ISA 70648 12.3: S_MOVRELD_B32, _B64 and S_MOVRELSD_2_B32 write the register
// M0 selects.
bool moves_relative(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOP1 &&
           (in.opcode == 0x30 || in.opcode == 0x31 || in.opcode == 0x49);
}

// The last write of a register before `inst`, searched up its block and the blocks that have one
// way in, so nothing between the two runs without the other. Its index, or kNone.
uint32_t last_writer(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins, uint32_t inst,
                     int reg) {
    uint32_t block = 0;
    while (block < cfg.blocks.size() &&
           (inst < cfg.blocks[block].first || inst > cfg.blocks[block].last))
        ++block;
    if (block >= cfg.blocks.size()) return kNone;
    for (uint32_t hop = 0; hop < cfg.blocks.size(); ++hop) {
        for (uint32_t at = hop ? cfg.blocks[block].last + 1 : inst;
             at-- > cfg.blocks[block].first;) {
            if (moves_relative(ins[at])) return kNone;
            bool writes = reg >= kVccWord && writes_vcc_as_mask(ins[at]);
            for_each_scalar_write(ins[at], [&](int base, uint32_t width) {
                writes |= reg >= base && reg < base + static_cast<int>(width);
            });
            if (writes) return at;
        }
        if (block == 0 || cfg.preds[block].size() != 1) return kNone;   // block 0 is entered too
        block = cfg.preds[block].front();
    }
    return kNone;
}

int scalar_operand(const Operand& operand) {
    const bool scalar = operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special;
    return scalar && operand.value <= kVccWord + 1 ? operand.value : -1;
}

}   // namespace

std::vector<KnownLanes> known_lanes(std::span<const Rdna2Inst> ins, const cfg::ExecValues& values,
                                    const std::vector<bool>& full, uint32_t wave_size) {
    const uint64_t wave = wave_size == 32 ? 0xffffffffull : ~0ull;
    std::vector<KnownLanes> known(values.values.size());
    const auto of = [&](uint32_t id) {
        if (id >= known.size()) return KnownLanes{};
        id = values.representative(id);
        return full[id] ? KnownLanes{wave, 0} : known[id];
    };
    const auto operand = [&](const Operand& source, uint32_t value) {
        if (value != kNone) return of(value);
        if (source.kind != OperandKind::InlineInt) return KnownLanes{};
        const auto bits = static_cast<uint64_t>(static_cast<int64_t>(source.value)) & wave;
        return KnownLanes{bits, ~bits & wave};
    };
    const auto evaluate = [&](uint32_t id) {
        const ExecValue& value = values.values[id];
        if (value.kind != ExecValue::Kind::Write || value.inst >= ins.size()) return known[id];
        const Rdna2Inst& in = ins[value.inst];
        const Operation op = operation_of(in, wave_size == 32);
        // A saveexec's own destination is the old EXEC, which has its own name.
        if (op.with_exec && value.location != cfg::kExecLocation) return known[id];
        const KnownLanes a = operand(in.src[0], values.operands[value.inst].left);
        const KnownLanes b = op.with_exec ? of(values.exec_before[value.inst])
                                          : operand(in.src[1], values.operands[value.inst].right);
        switch (op.kind) {
            case Operation::Kind::Copy: return a;
            case Operation::Kind::And: return both(a, b);
            case Operation::Kind::Or: return either(a, b);
            case Operation::Kind::AndNot: return both(a, inverted(b));
            case Operation::Kind::NotAnd: return both(inverted(a), b);
            case Operation::Kind::None: break;
        }
        // A subset has no lane its set does not have.
        if (id < values.subset_of.size() && values.subset_of[id] != kNone)
            return KnownLanes{0, of(values.subset_of[id]).off};
        return known[id];
    };
    // Nothing is known at first, and each step only adds, from what is already known.
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t id = 0; id < known.size(); ++id) {
            if (values.representative(id) != id) continue;
            const KnownLanes next = evaluate(id);
            const KnownLanes sum{known[id].on | next.on, known[id].off | next.off};
            if (sum == known[id]) continue;
            known[id] = sum;
            changed = true;
        }
    }
    for (uint32_t id = 0; id < known.size(); ++id) known[id] = of(id);
    return known;
}

// CONFIDENCE: HIGH -- ISA 70648 12.3: S_FF1 is the number of the lowest bit that is set, S_FLBIT the
// count of zeros above the highest one, so 63 (31) minus it is that bit's number.
uint32_t exec_lane_operand(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                           const cfg::ExecValues& values, uint32_t inst, uint32_t wave_size) {
    const bool wave32 = wave_size == 32;
    const auto writer = [&](uint32_t from, const Operand& of) {
        const int reg = scalar_operand(of);
        return reg < 0 ? kNone : last_writer(cfg, ins, from, reg);
    };
    const auto scans_exec = [&](uint32_t at, uint32_t narrow, uint32_t wide) {
        return ins[at].fmt == Rdna2Format::SOP1 && ins[at].opcode == (wave32 ? narrow : wide) &&
               is_exec(ins[at].src[0]);
    };
    const uint32_t index = writer(inst, ins[inst].src[1]);
    if (index == kNone) return kNone;
    if (scans_exec(index, kFf1I32B32, kSop1OpcodeFf1I32B64)) return values.exec_before[index];
    // s_sub_u32 (0x01) or s_sub_i32 (0x03): the wave's last lane minus the count.
    const Rdna2Inst& in = ins[index];
    if (in.fmt != Rdna2Format::SOP2 || (in.opcode != 0x01 && in.opcode != 0x03) ||
        in.src[0].kind != OperandKind::InlineInt ||
        in.src[0].value != static_cast<int>(wave_size) - 1)
        return kNone;
    const uint32_t count = writer(index, in.src[1]);
    if (count == kNone || !scans_exec(count, kSop1OpcodeFlbitI32B32, kSop1OpcodeFlbitI32B64))
        return kNone;
    return values.exec_before[count];
}

}   // namespace prosper::gpu::ir::analysis
