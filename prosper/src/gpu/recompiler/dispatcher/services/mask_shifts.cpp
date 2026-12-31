// mask_shifts.cpp -- a vector 64-bit shift whose value is a lane mask: v_lshrrev_b64 v[1:2], v12, vcc
// asks for the bits of the lanes from v12 on, usually to look its own quad up. On a host without the
// guest's wave the bits of the other lanes are known in the common phase only.
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/ir/ops/integer64_shifts.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"

#include <algorithm>
#include <array>

namespace prosper::gpu::dispatcher {

namespace {
constexpr std::array kShifts{kVop3OpcodeLshlrevB64, kVop3OpcodeLshrrevB64, kVop3OpcodeAshrrevI64};
}

void MaskShiftService::declare(DispatchEmission& e) {
    present = !e.plan.services.portable_mask_shift_pcs.empty();
    if (!present) return;
    pending_var = e.bool_var();
    mask_var = e.bool_var();
    write_var = e.bool_var();
    count_var = e.word_var();
    opcode_var = e.word_var();
    dst_var = e.word_var();
}

void MaskShiftService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(count_var, e.zero);
    e.b.store_function(opcode_var, e.zero);
    e.b.store_function(dst_var, e.zero);
}

void MaskShiftService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(mask_var, e.no);
    e.b.store_function(write_var, e.no);
}

uint32_t MaskShiftService::mask_of(const RegState& state, const Rdna2Inst& in) {
    if (in.src[1].kind == OperandKind::Special) return state.vcc;
    const auto saved = state.sreg_bool.find(in.src[1].value);
    return saved == state.sreg_bool.end() || state.sreg_bool_b32.contains(in.src[1].value)
               ? 0
               : saved->second;
}

bool MaskShiftService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const Operand& count = in.src[0];
    const uint32_t amount = count.kind == OperandKind::InlineInt
                                ? b.uconst(static_cast<uint32_t>(count.value))
                                : vgpr_or_zero(e, state, in, count.value);
    b.store_function(pending_var, e.yes);
    b.store_function(mask_var, mask_of(state, in));
    b.store_function(write_var, state.exec);
    b.store_function(count_var, b.ibin(Op_BitwiseAnd, amount, b.uconst(63)));
    b.store_function(opcode_var, b.uconst(in.opcode));
    b.store_function(dst_var, b.uconst(static_cast<uint32_t>(in.dst.value)));
    return true;
}

bool MaskShiftService::emit_phase(DispatchEmission& e, const WavePosition& at) const {
    if (!present) return true;
    auto& b = e.b;
    // The lanes of a wave arrive together, and a lane that was never launched has nothing pending:
    // its bit is clear, as the compare that wrote the mask left it.
    const uint32_t pending = b.load_function(b.t_bool, pending_var);
    b.cfg_scratch_store(
        b.linear_localid,
        b.sel(b.land(pending, b.load_function(b.t_bool, mask_var)), b.uconst(1), e.zero));
    b.barrier();
    // Lane 0 gathers the bits and leaves the two words where it and lane 1 put theirs.
    const uint32_t base = b.ibin(Op_ShiftLeftLogical, at.wave, b.uconst(6));
    const uint32_t gather = b.id(), gathered = b.id();
    b.emit_selmerge(gathered);
    b.emit_condbranch(b.ucmp(Op_IEqual, at.lane, e.zero), gather, gathered);
    b.emit_label(gather);
    std::array<uint32_t, 2> words{e.zero, e.zero};
    for (uint32_t lane = 0; lane < 64; ++lane) {
        const uint32_t index = b.ibin(Op_IAdd, base, b.uconst(lane));
        uint32_t bit = 0;
        if (b.local_count % 64 == 0) {
            bit = b.cfg_scratch_load(index);
        } else {
            const uint32_t launched = b.ucmp(Op_ULessThan, index, b.uconst(b.local_count));
            bit = b.sel(launched, b.cfg_scratch_load(b.sel(launched, index, e.zero)), e.zero);
        }
        uint32_t& word = words.at(lane / 32);
        word =
            b.ibin(Op_BitwiseOr, word, b.ibin(Op_ShiftLeftLogical, bit, b.uconst(lane % 32)));
    }
    b.cfg_scratch_store(base, words[0]);
    b.cfg_scratch_store(b.ibin(Op_IAdd, base, b.uconst(1)), words[1]);
    b.emit_branch(gathered);
    b.emit_label(gathered);
    b.barrier();

    const std::array mask{b.cfg_scratch_load(base),
                          b.cfg_scratch_load(b.ibin(Op_IAdd, base, b.uconst(1)))};
    const uint32_t count = b.load_function(b.t_u32, count_var);
    const uint32_t opcode = b.load_function(b.t_u32, opcode_var);
    std::array<uint32_t, 2> result{e.zero, e.zero};
    for (const uint32_t shift : kShifts) {
        const auto& def = *ir::find_integer64_shift(Rdna2Format::VOP3, shift);
        const auto shifted = ir::emit_integer64_shift_words(
            b, ir::emit_integer64_shift_result(b, def, [&](uint32_t source) {
                return source == 2 ? count : mask.at(source);
            }));
        const uint32_t is_this = b.ucmp(Op_IEqual, opcode, b.uconst(shift));
        for (size_t half = 0; half < 2; ++half)
            result.at(half) = b.sel(is_this, shifted.at(half), result.at(half));
    }
    const uint32_t dst = b.load_function(b.t_u32, dst_var);
    const uint32_t write = b.land(pending, b.load_function(b.t_bool, write_var));
    const auto is_written = [&](int reg, uint32_t half) {
        return b.ucmp(Op_IEqual, dst, b.uconst(static_cast<uint32_t>(reg) - half));
    };
    for (const int first : e.plan.services.portable_mask_shift_dsts)
        for (uint32_t half = 0; half < 2; ++half) {
            const auto destination = e.vars.vgprs.find(first + static_cast<int>(half));
            if (destination == e.vars.vgprs.end())
                return reject_cfg(b, 0, "missing-mask-shift-dst");
            b.store_function(destination->second,
                             b.sel(b.land(write, is_written(first + static_cast<int>(half), half)),
                                   result.at(half), b.load_function(b.t_u32, destination->second)));
        }
    // The write ends the scalars that lanes of these registers held, whatever EXEC says.
    const auto ended = [&](int reg) {
        return b.land(pending, b.lor(is_written(reg, 0), is_written(reg, 1)));
    };
    for (const auto& [slot, var] : e.vars.lane_words)
        b.store_function(var, b.sel(ended(slot.first), e.zero, b.load_function(b.t_u32, var)));
    for (const auto& [slot, var] : e.vars.lane_masks)
        b.store_function(var, b.bsel(ended(slot.first), e.no, b.load_function(b.t_bool, var)));
    b.barrier();
    return true;
}

}   // namespace prosper::gpu::dispatcher
