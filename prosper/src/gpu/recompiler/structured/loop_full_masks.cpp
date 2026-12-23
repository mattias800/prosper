// loop_full_masks.cpp -- see loop_full_masks.hpp.
#include "gpu/recompiler/structured/loop_full_masks.hpp"

#include "gpu/recompiler/rdna2_cfg_divergent_shapes.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <optional>

namespace prosper::gpu::structured {
namespace {

constexpr int kVcc = 106, kExec = 126;

bool is_scalar(const Operand& operand) {
    return operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special;
}

bool is_all_ones(const Operand& operand) {
    return operand.kind == OperandKind::InlineInt && operand.value == -1;
}

bool is_full(const FullMasks& at, const Operand& operand) {
    if (!is_scalar(operand)) return false;
    return operand.value == kExec ? at.exec : at.saved.contains(operand.value);
}

void forget(FullMasks& at, int first, int words, int mask_words) {
    std::erase_if(at.saved,
                  [&](int mask) { return mask < first + words && first < mask + mask_words; });
}

void forget_written(FullMasks& at, const Rdna2Inst& in, bool one_word_masks) {
    const int words = one_word_masks ? 1 : 2;
    for_each_scalar_write(
        in, [&](int first, uint32_t width) { forget(at, first, static_cast<int>(width), words); },
        one_word_masks);
    if (is_scalar(in.sdst)) forget(at, in.sdst.value, words, words);
    // The decoder names VCC as the destination of a V_CMPX too, which writes EXEC alone.
    if (in.fmt == Rdna2Format::VOPC && vopc_is_cmpx(in.opcode)) return;
    if (is_scalar(in.dst) && scalar_write_width(in) == 0) forget(at, in.dst.value, words, words);
    const bool carry = in.fmt == Rdna2Format::VOP2 && in.opcode >= 0x28u && in.opcode <= 0x2au;
    if (carry || in.fmt == Rdna2Format::VOPC) forget(at, kVcc, words, words);
}

// The mask moves and whole-quad widenings after which the emitter calls EXEC full.
bool exec_becomes_full(const FullMasks& before, const Rdna2Inst& in, bool one_word_masks) {
    if (in.fmt != Rdna2Format::SOP1 || in.dst.value != kExec || !is_scalar(in.dst)) return false;
    const Operand& from = in.src[0];
    const bool from_exec = is_scalar(from) && from.value == kExec;
    // The low half of a full EXEC written with ones, whatever the wave size.
    if (in.opcode == kSop1OpcodeMovB32 && is_all_ones(from) && before.exec) return true;
    if (in.opcode == (one_word_masks ? kSop1OpcodeMovB32 : kSop1OpcodeMovB64))
        return is_all_ones(from) || is_full(before, from);
    return in.opcode == (one_word_masks ? 0x09u : 0x0au) &&
           (is_all_ones(from) || (from_exec && before.exec));
}

FullMasks after(const FullMasks& before, const Rdna2Inst& in, bool one_word_masks) {
    if (rdna2_may_write_unnamed_register_or_leave_cfg(in)) return {};
    FullMasks at = before;
    forget_written(at, in, one_word_masks);
    if (rdna2_instruction_may_change_exec(in))
        at.exec = exec_becomes_full(before, in, one_word_masks);
    if (in.fmt != Rdna2Format::SOP1 || !is_scalar(in.dst) || in.dst.value >= kExec) return at;
    const bool saves = one_word_masks ? sop1_opcode_is_saveexec_b32(in.opcode)
                                      : sop1_opcode_is_saveexec_b64(in.opcode);
    const bool moves = in.opcode == (one_word_masks ? kSop1OpcodeMovB32 : kSop1OpcodeMovB64);
    if ((saves && before.exec) || (moves && is_full(before, in.src[0])))
        at.saved.insert(in.dst.value);
    return at;
}

FullMasks meet(const FullMasks& a, const FullMasks& c) {
    FullMasks both{a.exec && c.exec, {}};
    std::ranges::set_intersection(a.saved, c.saved, std::inserter(both.saved, both.saved.end()));
    return both;
}

uint32_t branch_target(const Rdna2Inst& in) {
    return static_cast<uint32_t>(static_cast<int64_t>(in.pc) + in.len_dwords + in.simm16);
}

bool is_branch(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP &&
           (in.opcode == kSoppOpcodeBranch ||
            (in.opcode >= kSoppOpcodeCbranchScc0 && in.opcode <= kSoppOpcodeCbranchExecnz));
}

using Range = std::vector<Rdna2Inst>;

class HeaderMasks {
public:
    HeaderMasks(const Range& loop, bool one_word_masks)
        : loop_(loop), one_word_masks_(one_word_masks), incoming_(loop.size()),
          reached_(loop.size()) {}

    // A greatest fixed point: the header starts as the preheader, and every edge back to it can only
    // take masks away.
    FullMasks solve(const FullMasks& preheader) {
        reach(0, preheader);
        while (!work_.empty()) {
            const size_t i = work_.back();
            work_.pop_back();
            if (!step(i)) return {};
        }
        return incoming_[0];
    }

private:
    void reach(size_t to, const FullMasks& state) {
        const FullMasks next = reached_[to] ? meet(incoming_[to], state) : state;
        if (reached_[to] && incoming_[to] == next) return;
        reached_[to] = true;
        incoming_[to] = next;
        work_.push_back(to);
    }

    bool step(size_t i) {
        const auto& in = loop_[i];
        FullMasks out = after(incoming_[i], in, one_word_masks_);
        const bool falls =
            !in.is_end && !(in.fmt == Rdna2Format::SOPP && in.opcode == kSoppOpcodeBranch);
        std::optional<size_t> target;
        if (is_branch(in)) {
            const uint32_t pc = branch_target(in);
            const bool inside = pc >= loop_.front().pc && pc <= loop_.back().pc;
            if (inside) {
                const auto at = std::ranges::lower_bound(loop_, pc, {}, &Rdna2Inst::pc);
                if (at == loop_.end() || at->pc != pc) return false;
                target = static_cast<size_t>(at - loop_.begin());
            }
            // The emitter calls EXEC narrow on both sides of the test that ends a loop.
            if (in.opcode >= kSoppOpcodeCbranchExecz && ends_a_loop(i, target)) out.exec = false;
        }
        if (target) reach(*target, out);
        if (falls && i + 1 < loop_.size()) reach(i + 1, out);
        return true;
    }

    bool ends_a_loop(size_t branch, std::optional<size_t> target) const {
        if (!target || *target <= branch) return true;
        const auto& last = loop_[*target - 1];   // of the region that the branch jumps over
        return is_branch(last) && branch_target(last) <= last.pc;
    }

    const Range& loop_;
    bool one_word_masks_;
    std::vector<FullMasks> incoming_;
    std::vector<bool> reached_;
    std::vector<size_t> work_;
};

}   // namespace

FullMasks full_masks_at_header(const std::vector<Rdna2Inst>& ins, uint32_t header_pc,
                               uint32_t backedge_pc, const FullMasks& preheader,
                               bool one_word_masks) {
    const auto first = std::ranges::lower_bound(ins, header_pc, {}, &Rdna2Inst::pc);
    const auto last = std::ranges::upper_bound(ins, backedge_pc, {}, &Rdna2Inst::pc);
    if (first >= last || first->pc != header_pc) return {};
    const Range loop(first, last);
    // A saved mask that the loop writes again counts as narrow: where two paths meet with
    // different saves the emitter calls it so, whatever they saved.
    FullMasks start = preheader;
    for (const auto& in : loop) forget_written(start, in, one_word_masks);
    return HeaderMasks(loop, one_word_masks).solve(start);
}

bool loop_may_write_mask(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                         const DivLoop& loop, int mask) {
    return std::ranges::any_of(ins, [&](const Rdna2Inst& in) {
        if (in.pc < loop.header_pc || in.pc > loop.backedge_pc) return false;
        FullMasks at{true, {mask}};
        // The emitter keeps a B32 mask by its low word; its pair counts here whatever the width.
        forget_written(at, in, b.wave_size == 32 && b.allow_b32_masks);
        return at.saved.empty() || rdna2_may_write_unnamed_register_or_leave_cfg(in);
    });
}

LoopNarrowing::LoopNarrowing(const SpirvCompute& b, RegState& rs, const std::vector<Rdna2Inst>& ins,
                             const DivLoop& loop)
    : header_pc_(loop.header_pc) {
    // The emitter calls EXEC narrow before the condition region of a loop that leaves on it.
    FullMasks preheader{!rs.exec_narrowed && loop.condition != DivLoop::Condition::Exec, {}};
    for (const auto& [mask, narrowed] : rs.sreg_bool_narrowed)
        if (!narrowed) preheader.saved.insert(mask);
    full_ = full_masks_at_header(ins, loop.header_pc, loop.backedge_pc, preheader,
                                 b.wave_size == 32 && b.allow_b32_masks);
    if (!full_.exec) rs.exec_narrowed = true;
    for (auto& [mask, narrowed] : rs.sreg_bool_narrowed)
        if (!full_.saved.contains(mask)) narrowed = true;
}

bool LoopNarrowing::holds(const SpirvCompute& b, const RegState& rs,
                          const std::optional<BackedgeMasks>& past_break) const {
    const auto& narrowed = past_break ? past_break->narrowed : rs.sreg_bool_narrowed;
    const bool exec_narrowed = past_break ? past_break->exec_narrowed : rs.exec_narrowed;
    int narrow = full_.exec && exec_narrowed ? kExec : -1;
    for (const int mask : full_.saved) {
        const auto now = narrowed.find(mask);
        if (now != narrowed.end() && now->second && rs.sreg_bool.contains(mask))
            narrow = mask;
    }
    if (narrow < 0) return true;
    log_recompile_diagnostic(
        b.diagnostic, "loop-header-mask-narrowed", "terminal",
        "header=%u: the header took s%d for all lanes, and the back edge brings "
        "a narrower mask",
        header_pc_, narrow);
    return false;
}

}   // namespace prosper::gpu::structured
