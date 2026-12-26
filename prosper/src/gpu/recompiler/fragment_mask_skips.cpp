// fragment_mask_skips.cpp -- see fragment_mask_skips.hpp.
#include "gpu/recompiler/fragment_mask_skips.hpp"

#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <map>
#include <optional>
#include <set>

namespace prosper::gpu {
namespace {

constexpr int kExec = 126;

enum class MaskOp : uint8_t { None, Copy, And, Or, AndNot, NotAnd };

// A bitwise operation on lane masks, one register word at a time: `words` of them.
struct MaskWords {
    MaskOp op = MaskOp::None;
    int words = 0;
};

MaskWords mask_op(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::SOP2) {
        const int words = in.opcode & 1u ? 2 : 1;
        switch (in.opcode & ~1u) {
            case 0x0e: return {MaskOp::And, words};
            case 0x10:
            case 0x12: return {MaskOp::Or, words};
            case 0x14: return {MaskOp::AndNot, words};
            default: return {};
        }
    }
    if (in.fmt != Rdna2Format::SOP1) return {};
    if (in.opcode == 0x03 || in.opcode == 0x09) return {MaskOp::Copy, 1};   // s_mov_b32, s_wqm_b32
    if (in.opcode == 0x04 || in.opcode == 0x0a) return {MaskOp::Copy, 2};   // s_mov_b64, s_wqm_b64
    return {};
}

// D = EXEC, EXEC = S0 op EXEC.
MaskWords saveexec_op(const Rdna2Inst& in, bool wave32) {
    if (in.fmt != Rdna2Format::SOP1) return {};
    const uint32_t first = wave32 && in.opcode >= 0x3c ? 0x3cu : 0x24u;
    const int words = first == 0x3cu ? 1 : 2;
    if (in.opcode == first) return {MaskOp::And, words};
    if (in.opcode == first + 1 || in.opcode == first + 2) return {MaskOp::Or, words};
    if (in.opcode == first + 3) return {MaskOp::AndNot, words};
    if (in.opcode == 0x37) return {MaskOp::NotAnd, 2};
    return wave32 && in.opcode == 0x44 ? MaskWords{MaskOp::NotAnd, 1} : MaskWords{};
}

// The registers and the spill lanes that are zero whenever the tested mask is.
class ZeroWords {
public:
    ZeroWords(bool wave32, int mask, int words) : wave32_(wave32) {
        set(mask, words, {true, true});
    }

    // No lane is active.
    bool exec() const { return zero(kExec) && (wave32_ || zero(kExec + 1)); }

    void apply(const Rdna2Inst& in) {
        if (rdna2_may_write_unnamed_register_or_leave_cfg(in)) {
            zero_.clear();
            return;
        }
        if (const MaskWords op = saveexec_op(in, wave32_); op.op != MaskOp::None) {
            const Pair saved = pair(kExec);
            const Pair now = result(op, pair_of(in.src[0]), saved);
            set(in.dst.value, op.words, saved);
            set(kExec, op.words, now);
            return;
        }
        const MaskWords op = mask_op(in);
        const Pair value = result(op, pair_of(in.src[0]), pair_of(in.src[1]));
        const Pair active = pair(kExec);
        // Whatever EXEC is, v_writelane_b32 writes its lane and v_readlane_b32 reads it.
        const bool saves = in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361u;
        const bool reloads = in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360u;
        const std::optional<int> slot = saves     ? lane_slot(in.dst.value, in.src[1])
                                        : reloads ? lane_slot(in.src[0].value, in.src[1])
                                                  : std::nullopt;
        const bool moved = slot && (saves ? pair_of(in.src[0])[0] : zero(*slot));

        for_each_scalar_write(in, [&](int base, uint32_t width) { forget(base, width); });
        if (in.dst.kind == OperandKind::Special) forget(in.dst.value, 2);
        // The saveexec forms without a rule above: s_orn2_saveexec_b64 can turn every lane on.
        if (in.fmt == Rdna2Format::SOP1 &&
            (sop1_opcode_writes_exec_b64(in.opcode) || sop1_opcode_writes_exec_b32(in.opcode)))
            forget(kExec, 2);
        if (op.op != MaskOp::None) set(in.dst.value, op.words, value);
        if (reloads && moved) zero_.insert(in.dst.value);
        // The mask of a compare or a carry has a zero for every lane that is not active.
        if (in.fmt == Rdna2Format::VOPC) {
            const bool named =
                in.dst.kind == OperandKind::SGPR || in.dst.kind == OperandKind::Special;
            if (!vopc_is_cmpx(in.opcode)) set_mask(named ? in.dst.value : kVcc, active);
        } else if (writes_vcc_as_mask(in)) {
            set_mask(kVcc, active);
        } else if (vop3_writes_mask_sdst(in)) {
            set_mask(in.sdst.value, active);
        }

        if (saves && slot) {
            zero_.erase(*slot);
            if (moved) zero_.insert(*slot);
        } else {
            for_each_possible_vector_write(in, kLastVgpr, [&](int reg) {
                zero_.erase(zero_.lower_bound(first_slot(reg)),
                            zero_.lower_bound(first_slot(reg + 1)));
            });
        }
    }

    // Both ways into a block. True when that changed this one.
    bool meet(const ZeroWords& other) {
        std::set<int> both;
        std::ranges::set_intersection(zero_, other.zero_, std::inserter(both, both.end()));
        const bool changed = both != zero_;
        zero_ = std::move(both);
        return changed;
    }

private:
    using Pair = std::array<bool, 2>;   // whether the low and the high word are zero

    static constexpr int kVcc = 106, kNull = 125, kLastVgpr = 255;
    static int first_slot(int vgpr) { return 1024 + vgpr * 64; }
    std::optional<int> lane_slot(int vgpr, const Operand& lane) const {
        if (lane.kind != OperandKind::InlineInt) return std::nullopt;
        return first_slot(vgpr) + (lane.value & (wave32_ ? 31 : 63));
    }
    bool zero(int word) const { return zero_.contains(word); }
    Pair pair(int reg) const { return {zero(reg), zero(reg + 1)}; }
    Pair pair_of(const Operand& o) const {
        if (o.kind == OperandKind::InlineInt) return {o.value == 0, o.value == 0};
        if (o.kind != OperandKind::SGPR && o.kind != OperandKind::Special) return {};
        return pair(o.value);
    }
    static bool result(MaskOp op, bool a, bool b) {
        switch (op) {
            case MaskOp::Copy:
            case MaskOp::AndNot: return a;
            case MaskOp::And: return a || b;
            case MaskOp::Or: return a && b;
            case MaskOp::NotAnd: return b;
            default: return false;
        }
    }
    static Pair result(const MaskWords& op, const Pair& a, const Pair& b) {
        return {result(op.op, a[0], b[0]), result(op.op, a[1], b[1])};
    }
    void forget(int first, uint32_t count) {
        for (uint32_t word = 0; word < count; ++word) zero_.erase(first + static_cast<int>(word));
    }
    void set(int first, int words, const Pair& is_zero) {
        if (first == kNull) return;
        forget(first, static_cast<uint32_t>(words));
        for (int word = 0; word < words; ++word)
            if (is_zero.at(static_cast<size_t>(word))) zero_.insert(first + word);
    }

    // Only a 64-lane wave's mask is known to fill the second word.
    void set_mask(int first, const Pair& is_zero) {
        forget(first, 2);
        set(first, wave32_ ? 1 : 2, is_zero);
    }

    bool wave32_;
    std::set<int> zero_;
};

// An export of no component still says which pixels live: those of its EXEC.
bool shows_something(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::EXP) return true;
    const Rdna2MemoryAccess access = rdna2_instruction_effects(in).memory.access;
    return access == Rdna2MemoryAccess::Store || access == Rdna2MemoryAccess::Atomic ||
           access == Rdna2MemoryAccess::Gws;
}

int64_t jump_target(const Rdna2Inst& in) {
    return int64_t{in.pc} + in.len_dwords + in.simm16;
}

bool is_jump(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP &&
           (in.opcode == 0x02 || (in.opcode >= 0x04 && in.opcode <= 0x09));
}

// Whether the program ends from `pc` on, without a branch, and no lane shows or stores anything. The
// code there may be behind the first s_endpgm.
bool ends_unseen(std::span<const uint32_t> code, int64_t pc, ZeroWords masks) {
    constexpr size_t kLongest = 256;   // dwords; such an end is a few instructions
    if (pc < 0) return false;
    const auto start = static_cast<uint64_t>(pc);
    for (uint64_t at = start; at < code.size() && at - start < kLongest;) {
        const Rdna2Inst in = rdna2_decode_one(code.data() + at, code.size() - at);
        if (in.fmt == Rdna2Format::Unknown || !in.len_dwords) return false;
        if (in.is_end) return true;
        if (is_jump(in) || rdna2_instruction_effects(in).control != Rdna2ControlFlow::None)
            return false;
        if (shows_something(in) && !masks.exec()) return false;
        masks.apply(in);
        at += in.len_dwords;
    }
    return false;
}

}   // namespace

bool mask_branch_skips_only_dead_lanes(const std::vector<Rdna2Inst>& ins,
                                       std::span<const uint32_t> code, size_t test, size_t branch,
                                       bool wave32) {
    const auto at = [&](int64_t pc) -> std::optional<size_t> {
        const auto found =
            std::ranges::find(ins, pc, [](const Rdna2Inst& in) { return int64_t{in.pc}; });
        if (found == ins.end()) return std::nullopt;
        return static_cast<size_t>(found - ins.begin());
    };
    const MaskWords saves_exec = saveexec_op(ins[test], wave32);
    const ZeroWords tested = saves_exec.op != MaskOp::None
                                 ? ZeroWords(wave32, kExec, saves_exec.words)
                                 : ZeroWords(wave32, ins[test].dst.value, mask_op(ins[test]).words);
    const int64_t exit_pc = jump_target(ins[branch]);
    if (exit_pc <= int64_t{ins[branch].pc} || !ends_unseen(code, exit_pc, tested)) return false;

    std::map<size_t, ZeroWords> entry;
    std::vector<size_t> work{branch + 1};
    entry.emplace(branch + 1, tested);
    const auto flow_to = [&](size_t next, const ZeroWords& masks) {
        const auto [known, first] = entry.try_emplace(next, masks);
        if (first || known->second.meet(masks)) work.push_back(next);
    };
    while (!work.empty()) {
        const size_t i = work.back();
        work.pop_back();
        const Rdna2Inst& in = ins[i];
        ZeroWords masks = entry.at(i);
        if (in.is_end) continue;
        if (shows_something(in) && !masks.exec()) return false;
        const auto control = rdna2_instruction_effects(in).control;
        masks.apply(in);
        const bool jumps = is_jump(in);
        if (!jumps && control != Rdna2ControlFlow::None && control != Rdna2ControlFlow::End)
            return false;
        if (jumps) {
            if (const auto target = at(jump_target(in)))
                flow_to(*target, masks);
            else if (!ends_unseen(code, jump_target(in), masks))
                return false;
            if (in.opcode == 0x02) continue;
        }
        if (i + 1 == ins.size()) return false;
        flow_to(i + 1, masks);
    }
    return true;
}

}   // namespace prosper::gpu
