#include "gpu/recompiler/rdna2_cfg_local_index_waterfall.hpp"
#include "gpu/recompiler/rdna2_cfg_m0_retirement.hpp"

#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_cfg_scalar_merge.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <vector>

namespace prosper::gpu {
namespace {
bool scalar(const Operand& operand, int reg) {
    return (operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special) &&
           operand.value == reg;
}

bool move(const Rdna2Inst& in, int destination, int source, bool pair) {
    return in.fmt == Rdna2Format::SOP1 &&
           in.opcode == (pair ? kSop1OpcodeMovB64 : kSop1OpcodeMovB32) &&
           scalar(in.dst, destination) && scalar(in.src[0], source);
}

bool ordinary_pair(const Operand& operand) {
    return operand.kind == OperandKind::SGPR && operand.value >= 0 && operand.value <= 104;
}

bool writes_word(const Rdna2Inst& in, int reg) {
    bool writes = false;
    for_each_scalar_write(in, [&](int first, uint32_t width) {
        writes |= reg >= first && reg < first + static_cast<int>(width);
    });
    return writes;
}

// Both mask pairs must still be copies of the same EXEC cohort. A branch into the
// middle of these definitions, an unknown effect or an EXEC change invalidates it.
// A second waterfall over the same lanes copies nothing out of EXEC: the first one's end puts EXEC
// back from `saved`, which makes the two equal again, and `remain` is then copied from `saved`.
bool saved_cohort_prefix(const std::vector<Rdna2Inst>& ins, size_t read, int remain, int saved,
                         size_t& first) {
    size_t remain_at = ins.size(), saved_at = ins.size();
    for (size_t at = read; at-- > 0;) {
        const auto& in = ins[at];
        if (remain_at == ins.size() && (writes_word(in, remain) || writes_word(in, remain + 1))) {
            if (!move(in, remain, 126, true) && !move(in, remain, saved, true)) return false;
            remain_at = at;
        }
        if (saved_at == ins.size() && (writes_word(in, saved) || writes_word(in, saved + 1))) {
            if (!move(in, saved, 126, true)) return false;
            saved_at = at;
        } else if (saved_at == ins.size() && move(in, 126, saved, true)) {
            saved_at = at;
        }
        if (remain_at != ins.size() && saved_at != ins.size()) break;
    }
    if (remain_at == ins.size() || saved_at == ins.size()) return false;
    // A copy of `saved` from before `saved` took this EXEC holds other lanes.
    if (remain_at < saved_at && move(ins[remain_at], remain, saved, true)) return false;
    first = std::min(remain_at, saved_at);
    for (size_t at = first; at < read; ++at) {
        const auto& in = ins[at];
        const bool restores_cohort = at == saved_at && at == first;
        if (in.is_end || rdna2_escapes_decoded_effects(in) ||
            (rdna2_instruction_may_change_exec(in) && !restores_cohort) ||
            (in.fmt == Rdna2Format::SOPP && !sopp_is_noop(in)))
            return false;
    }
    return true;
}

// `restore` is the instruction that puts the saved EXEC back. Reloads of spilled scalars may stand
// between the latch and it, so the index can already hold another value there.
bool unobservable_after(const std::vector<Rdna2Inst>& ins, size_t latch, size_t restore,
                        int index) {
    const auto& restore_m0 = ins[restore + 1];
    if ((restore_m0.fmt != Rdna2Format::SOP1 || restore_m0.opcode != kSop1OpcodeMovB32 ||
         !scalar(restore_m0.dst, 124) || scalar(restore_m0.src[0], index) ||
         scalar(restore_m0.src[0], 124)) &&
        !deferred_waterfall_m0_retirement(ins, restore + 1, index))
        return false;
    // CMPX on gfx10 writes EXEC only; the allowed body and tail also preserve VCC.
    // An outside VCC read therefore observes the same pre-waterfall generation.
    return sgpr_dead_at_merge(ins, ins[latch + 1].pc, index);
}

// The EXEC restore after the latch. The compiler may schedule reloads of spilled scalars before it:
// V_READLANE_B32 with a constant lane ignores EXEC, so it does the same on either side.
size_t exec_restore_at(const std::vector<Rdna2Inst>& ins, size_t body, size_t tail, int remain) {
    constexpr size_t kMaxReloads = 8;
    size_t at = tail + 3;
    for (; at < ins.size() && at - (tail + 3) < kMaxReloads; ++at) {
        const auto& in = ins[at];
        if (in.fmt != Rdna2Format::VOP3 || in.opcode != kVop3OpcodeReadlaneB32) break;
        if (in.has_modifier || in.src[0].kind != OperandKind::VGPR ||
            in.src[1].kind != OperandKind::InlineInt ||
            // The decoder files this SGPR under VDST, with a VGPR kind.
            in.dst.value < 0 || in.dst.value > 105 || in.dst.value == remain ||
            in.dst.value == remain + 1)
            return ins.size();
        for (size_t moved = body; moved < tail; ++moved)
            if (ins[moved].dst.value == in.src[0].value) return ins.size();
    }
    if (at + 1 >= ins.size()) return ins.size();
    const auto& restore = ins[at];
    if (restore.fmt != Rdna2Format::SOP1 || restore.opcode != kSop1OpcodeMovB64 ||
        !scalar(restore.dst, 126) || !ordinary_pair(restore.src[0]))
        return ins.size();
    for (size_t reload = tail + 3; reload < at; ++reload)
        if (writes_word(ins[reload], restore.src[0].value) ||
            writes_word(ins[reload], restore.src[0].value + 1))
            return ins.size();
    return at;
}

size_t relative_moves_end(const std::vector<Rdna2Inst>& ins, size_t first) {
    bool moved = false;
    size_t tail = first;
    while (tail < ins.size()) {
        const auto& in = ins[tail];
        if (sopp_is_noop(in)) {
            ++tail;
            continue;
        }
        if (in.fmt != Rdna2Format::VOP1 || in.opcode != 0x43 ||
            in.src[0].kind != OperandKind::VGPR || in.has_modifier || in.has_dpp || in.has_sdwa)
            break;
        moved = true;
        ++tail;
    }
    return moved ? tail : ins.size();
}
} // namespace

std::optional<LocalIndexWaterfall> local_index_waterfall(const std::vector<Rdna2Inst>& ins,
                                                         uint32_t read_pc) {
    const auto read =
        std::find_if(ins.begin(), ins.end(), [&](const auto& in) { return in.pc == read_pc; });
    if (read == ins.end() || ins.empty() || !ins.back().is_end) return std::nullopt;
    const size_t at = static_cast<size_t>(read - ins.begin());
    if (at + 8 >= ins.size() || read->fmt != Rdna2Format::VOP1 ||
        !rdna2_lane_read_writes_sgpr(*read) || read->dst.value < 0 || read->dst.value > 105 ||
        read->src[0].kind != OperandKind::VGPR || read->has_modifier || read->has_dpp ||
        read->has_sdwa)
        return std::nullopt;
    const int index = read->dst.value;
    const auto& compare = ins[at + 1];
    if (compare.fmt != Rdna2Format::VOPC || compare.opcode != kVopcOpcodeCmpxEqU32 ||
        compare.has_modifier || compare.has_dpp || compare.has_sdwa ||
        !scalar(compare.src[0], index) || compare.src[1] != read->src[0] ||
        !move(ins[at + 2], 124, index, false))
        return std::nullopt;
    const size_t tail = relative_moves_end(ins, at + 3);
    if (tail + 5 >= ins.size()) return std::nullopt;
    const auto& andn2 = ins[tail];
    if (andn2.fmt != Rdna2Format::SOP2 || andn2.opcode != 0x15 || !ordinary_pair(andn2.dst) ||
        andn2.src[0] != andn2.dst || !scalar(andn2.src[1], 126))
        return std::nullopt;
    const int remain = andn2.dst.value;
    const auto& latch = ins[tail + 2];
    if (!move(ins[tail + 1], 126, remain, true) || latch.fmt != Rdna2Format::SOPP ||
        latch.opcode != 0x05 || latch.simm16 >= 0 || branch_target(latch) != read_pc)
        return std::nullopt;
    const size_t restored = exec_restore_at(ins, at + 3, tail, remain);
    if (restored == ins.size()) return std::nullopt;
    const auto& restore = ins[restored];
    const int saved = restore.src[0].value;
    if (std::abs(remain - saved) < 2 || (index >= remain && index <= remain + 1) ||
        (index >= saved && index <= saved + 1))
        return std::nullopt;
    size_t first = 0;
    if (!saved_cohort_prefix(ins, at, remain, saved, first) ||
        !unobservable_after(ins, tail + 2, restored, index))
        return std::nullopt;
    // The packet ends with the move that puts M0 back, or, when the program lets M0 go, with EXEC's
    // restore: the head of another loop may stand right behind it.
    const auto& behind = ins[restored + 1];
    const bool restores_m0 = behind.fmt == Rdna2Format::SOP1 &&
                             behind.opcode == kSop1OpcodeMovB32 && scalar(behind.dst, 124);
    const uint32_t last_pc = ins[restores_m0 ? restored + 1 : restored].pc;
    for (const auto& in : ins) {
        if (rdna2_escapes_decoded_effects(in)) return std::nullopt;
        if (in.pc == latch.pc || in.fmt != Rdna2Format::SOPP ||
            !sopp_opcode_is_direct_branch(in.opcode))
            continue;
        const uint32_t target = branch_target(in);
        if (target > ins[first].pc && target <= last_pc) return std::nullopt;
    }
    if (!waterfall_branches(ins).contains(latch.pc)) return std::nullopt;
    return LocalIndexWaterfall{latch.pc, saved};
}

uint32_t local_index_waterfall_latch(const std::vector<Rdna2Inst>& ins, uint32_t read_pc) {
    const auto packet = local_index_waterfall(ins, read_pc);
    return packet ? packet->latch_pc : UINT32_MAX;
}
uint32_t local_index_waterfall_read_pc(const std::vector<Rdna2Inst>& ins, const Rdna2Inst& in) {
    const auto found = std::find(ins.begin(), ins.end(), in);
    if (found == ins.end()) return UINT32_MAX;
    const auto at = static_cast<std::size_t>(found - ins.begin());
    std::size_t candidate = at;
    for (;;) {
        const auto& read = ins[candidate];
        if (read.fmt == Rdna2Format::VOP1 && rdna2_lane_read_writes_sgpr(read)) {
            const uint32_t latch = local_index_waterfall_latch(ins, read.pc);
            if (latch == UINT32_MAX) return UINT32_MAX;
            const bool copy = at == candidate + 2 && move(in, 124, read.dst.value, false);
            const bool body = at >= candidate + 3 && in.pc < latch && in.fmt == Rdna2Format::VOP1 &&
                              in.opcode == 0x43;
            return at == candidate || copy || body ? read.pc : UINT32_MAX;
        }
        if (!candidate) return UINT32_MAX;
        --candidate;
    }
}
} // namespace prosper::gpu
