// known_lanes.cpp -- see known_lanes.hpp.
#include "gpu/recompiler/ir/analysis/known_lanes.hpp"

#include "gpu/recompiler/ir/analysis/state_words.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_recompile_shared.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <bit>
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

uint32_t block_of(const cfg::GuestCfg& cfg, uint32_t inst) {
    const auto holds = [&](const cfg::GuestBlock& block) {
        return block.first <= inst && inst <= block.last;
    };
    const auto found = std::ranges::find_if(cfg.blocks, holds);
    return found == cfg.blocks.end() ? kNone : static_cast<uint32_t>(found - cfg.blocks.begin());
}

// The last write of a register before `inst`, searched up its block and the blocks that have one
// way in, so nothing between the two runs without the other. Its index, or kNone.
uint32_t last_writer(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins, uint32_t inst,
                     int reg) {
    uint32_t block = block_of(cfg, inst);
    if (block == kNone) return kNone;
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

// No instruction that can have run before `inst` writes v0.
bool v0_is_the_launchs(std::span<const Rdna2Inst> ins, uint32_t inst) {
    uint32_t last = inst;   // the last instruction that can run before it
    for (uint32_t at = inst; at < ins.size(); ++at)
        if (ins[at].fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(ins[at].opcode) &&
            branch_target(ins[at]) <= ins[last].pc)
            last = at;
    for (uint32_t at = 0; at <= last; ++at)
        if (writes_vgpr(ins[at], 0)) return false;
    return true;
}

// The lanes in which a comparison of the launch's v0 with a constant holds. A lane that is off
// writes 0, so only a comparison under a full EXEC (`full`) shows a lane to be on.
// CONFIDENCE: HIGH -- ISA 70648 12.7: per type EQ is F + 2 and NE is F + 5; F is 0x80 for I32 and
// 0xC0 for U32, and 0x10 more also writes EXEC.
KnownLanes compared_with_v0(std::span<const Rdna2Inst> ins, uint32_t inst, bool full, uint64_t wave,
                            LaneNumberInV0 v0) {
    const Rdna2Inst& in = ins[inst];
    const bool sdwa_whole = !in.has_sdwa || (in.sdwa_src0_sel == 6 && in.sdwa_src1_sel == 6);
    if (!v0.modulo || (in.fmt != Rdna2Format::VOPC && in.fmt != Rdna2Format::VOP3) || in.has_dpp ||
        !sdwa_whole || in.opcode >= 0x100)
        return {};
    const uint32_t test = in.opcode & ~0x50u;
    if (test != 0x82 && test != 0x85) return {};
    const auto is_v0 = [](const Operand& of) {
        return of.kind == OperandKind::VGPR && of.value == 0;
    };
    const Operand& constant = is_v0(in.src[1]) ? in.src[0] : in.src[1];
    if ((!is_v0(in.src[0]) && !is_v0(in.src[1])) || constant.kind != OperandKind::InlineInt ||
        constant.value < 0 || !v0_is_the_launchs(ins, inst))
        return {};
    const auto x = static_cast<uint32_t>(constant.value);
    uint64_t equal = 0;   // the lanes that can have it
    for (uint32_t lane = 0; lane < 64; ++lane)
        if (lane % v0.modulo == x % v0.modulo && (!v0.exact || x < v0.modulo))
            equal |= uint64_t{1} << lane;
    equal &= wave;
    KnownLanes known{0, ~equal & wave};
    if (v0.exact) known.on = equal;
    if (test == 0x85) known = inverted(known);
    if (!full) known.on = 0;
    return known;
}

int scalar_operand(const Operand& operand) {
    const bool scalar = operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special;
    return scalar && operand.value <= kVccWord + 1 ? operand.value : -1;
}

// The EXEC value whose negative the mask operand `source` of `inst` is: 0 - EXEC, in Wave64 dword
// by dword with the borrow. kNone where it is not one.
// CONFIDENCE: HIGH -- ISA 70648 12.1: S_SUB_U32/I32 and S_SUBB_U32 subtract S1 from S0. SCC is the
// borrow after S_SUB_U32 and signed overflow after S_SUB_I32, so only Wave32 may use the latter.
uint32_t negated_exec(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                      const cfg::ExecValues& values, uint32_t inst, const Operand& source,
                      bool wave32) {
    const int reg = scalar_operand(source);
    if (reg < 0) return kNone;
    const auto negates = [&](uint32_t at, uint32_t half, bool borrows) {
        if (at == kNone || ins[at].fmt != Rdna2Format::SOP2) return false;
        const Rdna2Inst& in = ins[at];
        const bool opcode = borrows ? in.opcode == 0x05
                                    : in.opcode == 0x01 || (wave32 && in.opcode == 0x03);
        return opcode && in.src[0].kind == OperandKind::InlineInt && in.src[0].value == 0 &&
               (in.src[1].kind == OperandKind::SGPR || in.src[1].kind == OperandKind::Special) &&
               in.src[1].value == kExecWord + static_cast<int>(half);
    };
    const uint32_t low = last_writer(cfg, ins, inst, reg);
    if (!negates(low, 0, false)) return kNone;
    const uint32_t of = values.exec_before[low];
    if (of == kNone || wave32) return of;
    const uint32_t high = last_writer(cfg, ins, inst, reg + 1);
    if (!negates(high, 1, true) || last_scc_writer(cfg, ins, block_of(cfg, high), high) != low)
        return kNone;
    const uint32_t then = values.exec_before[high];
    return then != kNone && values.representative(then) == values.representative(of) ? of : kNone;
}

// Two's complement: the lowest bit that is set stays, those above it are inverted.
KnownLanes negative(const KnownLanes& of, uint64_t wave) {
    const int first = first_lane_of(of);
    if (first < 0) return {};
    const uint64_t lowest = uint64_t{1} << first;
    const uint64_t above = wave & ~(lowest | (lowest - 1));
    return {lowest | (of.off & above), (lowest - 1) | (of.on & above)};
}

}   // namespace

uint32_t last_scc_writer(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins, uint32_t block,
                         uint32_t end) {
    for (uint32_t hop = 0; hop < cfg.blocks.size() && block < cfg.blocks.size(); ++hop) {
        for (uint32_t at = hop ? cfg.blocks[block].last + 1 : end;
             at-- > cfg.blocks[block].first;) {
            const auto& row = rdna2_instruction_effects(ins[at]);
            if (!row.describes_sources()) return kNone;
            if (row.implicit_writes & kRdna2ImplicitScc) return at;
        }
        if (block == 0 || cfg.preds[block].size() != 1) return kNone;   // block 0 is entered too
        block = cfg.preds[block].front();
    }
    return kNone;
}

int first_lane_of(const KnownLanes& known) {
    if (!known.on) return -1;
    const int lane = std::countr_zero(known.on);
    const uint64_t below = (uint64_t{1} << lane) - 1;
    return (known.off & below) == below ? lane : -1;
}

// CONFIDENCE: HIGH -- threads are numbered X first, then Y, then Z, and fill the lanes of the
// group's waves in that order (ISA 70648 3.10; prosper launches its own groups the same way).
LaneNumberInV0 lane_number_in_v0(uint32_t local_x, uint32_t local_y, uint32_t local_z,
                                 uint32_t wave_size) {
    if (!local_x || !local_y || !local_z) return {};
    if (local_x % wave_size == 0) return {wave_size, local_x == wave_size};
    if (wave_size % local_x == 0) return {local_x, true};
    if (local_y * local_z == 1) return {wave_size, local_x < wave_size};
    return {};
}

std::vector<KnownLanes> known_lanes(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                                    const cfg::ExecValues& values,
                                    const std::vector<bool>& full, uint32_t wave_size,
                                    LaneNumberInV0 v0) {
    const uint64_t wave = wave_size == 32 ? 0xffffffffull : ~0ull;
    std::vector<KnownLanes> known(values.values.size());
    const auto of = [&](uint32_t id) {
        if (id >= known.size()) return KnownLanes{};
        id = values.representative(id);
        return full[id] ? KnownLanes{wave, 0} : known[id];
    };
    const auto operand = [&](uint32_t inst, const Operand& source, uint32_t value) {
        if (value != kNone) return of(value);
        if (const uint32_t exec =
                negated_exec(cfg, ins, values, inst, source, wave_size == 32);
            exec != kNone)
            return negative(of(exec), wave);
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
        const KnownLanes a = operand(value.inst, in.src[0], values.operands[value.inst].left);
        const KnownLanes b = op.with_exec ? of(values.exec_before[value.inst])
                                          : operand(value.inst, in.src[1], values.operands[value.inst].right);
        switch (op.kind) {
            case Operation::Kind::Copy: return a;
            case Operation::Kind::And: return both(a, b);
            case Operation::Kind::Or: return either(a, b);
            case Operation::Kind::AndNot: return both(a, inverted(b));
            case Operation::Kind::NotAnd: return both(inverted(a), b);
            case Operation::Kind::None: break;
        }
        const uint32_t before = values.exec_before[value.inst];
        KnownLanes made = compared_with_v0(
            ins, value.inst, before != kNone && full[values.representative(before)], wave, v0);
        // A subset has no lane its set does not have.
        if (id < values.subset_of.size() && values.subset_of[id] != kNone)
            made.off |= of(values.subset_of[id]).off;
        return made == KnownLanes{} ? known[id] : made;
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

uint32_t first_lane_scan(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins, uint32_t inst,
                         uint32_t wave_size) {
    const int reg = scalar_operand(ins[inst].src[1]);
    const uint32_t scan = reg < 0 ? kNone : last_writer(cfg, ins, inst, reg);
    return scan != kNone && ins[scan].fmt == Rdna2Format::SOP1 &&
                   ins[scan].opcode == (wave_size == 32 ? kFf1I32B32 : kSop1OpcodeFf1I32B64)
               ? scan
               : kNone;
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
