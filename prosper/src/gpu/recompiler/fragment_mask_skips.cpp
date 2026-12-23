// fragment_mask_skips.cpp -- see fragment_mask_skips.hpp.
#include "gpu/recompiler/fragment_mask_skips.hpp"

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <optional>
#include <set>

namespace prosper::gpu {
namespace {

constexpr int kExec = 126;

enum class MaskOp : uint8_t { None, Copy, And, Or, AndNot, NotAnd };

// The lane-mask operation of `in`. A Wave32 program may use both widths.
MaskOp mask_op(const Rdna2Inst& in, bool wave32) {
    if (in.fmt == Rdna2Format::SOP2) {
        if (!wave32 && !(in.opcode & 1u)) return MaskOp::None;   // half a mask
        switch (in.opcode & ~1u) {
            case 0x0e: return MaskOp::And;
            case 0x10:
            case 0x12: return MaskOp::Or;
            case 0x14: return MaskOp::AndNot;
            default: return MaskOp::None;
        }
    }
    if (in.fmt != Rdna2Format::SOP1) return MaskOp::None;
    if (in.opcode == 0x04 || in.opcode == 0x0a) return MaskOp::Copy;   // s_mov_b64, s_wqm_b64
    if (wave32 && (in.opcode == 0x03 || in.opcode == 0x09)) return MaskOp::Copy;
    return MaskOp::None;
}

// D = EXEC, EXEC = S0 op EXEC.
MaskOp saveexec_op(const Rdna2Inst& in, bool wave32) {
    if (in.fmt != Rdna2Format::SOP1) return MaskOp::None;
    const uint32_t first = wave32 && in.opcode >= 0x3c ? 0x3cu : 0x24u;
    if (in.opcode == first) return MaskOp::And;
    if (in.opcode == first + 1 || in.opcode == first + 2) return MaskOp::Or;
    if (in.opcode == first + 3) return MaskOp::AndNot;
    return in.opcode == 0x37 || (wave32 && in.opcode == 0x44) ? MaskOp::NotAnd : MaskOp::None;
}

// The masks that are empty whenever the tested one is, by their first register; EXEC is 126.
class EmptyMasks {
public:
    EmptyMasks(bool wave32, std::set<int> masks) : wave32_(wave32), masks_(std::move(masks)) {}

    bool exec() const { return masks_.contains(kExec); }

    void apply(const Rdna2Inst& in) {
        if (const MaskOp op = saveexec_op(in, wave32_); op != MaskOp::None) {
            const bool saved = exec(), now = result(op, empty(in.src[0]), saved);
            forget(in.dst.value, 2);
            set(in.dst.value, saved);
            set(kExec, now);
            return;
        }
        const MaskOp op = mask_op(in, wave32_);
        const bool value = op != MaskOp::None && result(op, empty(in.src[0]), empty(in.src[1]));
        const bool compare = in.fmt == Rdna2Format::VOPC || vop3_writes_mask_sdst(in);
        const bool narrows_exec = in.fmt == Rdna2Format::VOPC && vopc_is_cmpx(in.opcode);
        const bool in_exec = exec();
        if (in.fmt == Rdna2Format::VOPC && !narrows_exec) {
            const int dst = in.dst.kind == OperandKind::SGPR ? in.dst.value : 106;
            forget(dst, 2);
            set(dst, in_exec);   // a compare leaves the bits of the other lanes at zero
        } else if (names_scalar(in.dst) && !narrows_exec) {
            forget(in.dst.value, std::max(1, static_cast<int>(scalar_write_width(in))));
            set(in.dst.value, value);
        }
        if (compare && in.fmt != Rdna2Format::VOPC) {
            forget(in.sdst.value, 2);
            set(in.sdst.value, in_exec);
        }
    }

    // Both ways into a block. True when that changed this one.
    bool meet(const EmptyMasks& other) {
        std::set<int> both;
        std::ranges::set_intersection(masks_, other.masks_, std::inserter(both, both.end()));
        const bool changed = both != masks_;
        masks_ = std::move(both);
        return changed;
    }

private:
    static bool names_scalar(const Operand& o) {
        return o.kind == OperandKind::SGPR || o.kind == OperandKind::Special;
    }
    bool empty(const Operand& o) const {
        if (o.kind == OperandKind::InlineInt) return o.value == 0;
        return names_scalar(o) && masks_.contains(o.value);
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
    // A pair is known by its first register, so a write also ends the pair that starts one below.
    void forget(int first, int count) {
        for (int reg = first - 1; reg < first + count; ++reg) masks_.erase(reg);
    }
    void set(int reg, bool is_empty) {
        if (is_empty) masks_.insert(reg);
    }

    bool wave32_;
    std::set<int> masks_;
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
bool ends_unseen(std::span<const uint32_t> code, int64_t pc, EmptyMasks masks) {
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
    const bool saves_exec = saveexec_op(ins[test], wave32) != MaskOp::None;
    const EmptyMasks tested(wave32, {saves_exec ? kExec : ins[test].dst.value});
    const int64_t exit_pc = jump_target(ins[branch]);
    if (exit_pc <= int64_t{ins[branch].pc} || !ends_unseen(code, exit_pc, tested)) return false;

    std::map<size_t, EmptyMasks> entry;
    std::vector<size_t> work{branch + 1};
    entry.emplace(branch + 1, tested);
    const auto flow_to = [&](size_t next, const EmptyMasks& masks) {
        const auto [known, first] = entry.try_emplace(next, masks);
        if (first || known->second.meet(masks)) work.push_back(next);
    };
    while (!work.empty()) {
        const size_t i = work.back();
        work.pop_back();
        const Rdna2Inst& in = ins[i];
        EmptyMasks masks = entry.at(i);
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
