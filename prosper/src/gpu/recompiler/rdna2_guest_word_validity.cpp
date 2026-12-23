// rdna2_guest_word_validity.cpp -- see rdna2_guest_word_validity.hpp.
#include "gpu/recompiler/rdna2_guest_word_validity.hpp"

#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"
#include "gpu/recompiler/rdna2_spilled_mask_halves.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>

namespace prosper::gpu {

namespace {

// The first scalar register that `in` reads as data and `test` holds for, or -1. Scalar memory and
// image instructions name descriptors, which the resource table supplies.
template <class Test>
int first_scalar_read(const Rdna2Inst& in, uint32_t wave_size, Test test) {
    if (in.fmt == Rdna2Format::SMEM || in.fmt == Rdna2Format::MIMG) return -1;
    const bool buffer = in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF;
    for (uint32_t source = buffer ? 2 : 0; source < in.n_src && source < 3; ++source) {
        const Operand& operand = in.src[source];
        const bool scalar =
            operand.kind == OperandKind::SGPR ||
            (operand.kind == OperandKind::Special && operand.value >= 106 && operand.value <= 124);
        if (!scalar) continue;
        uint32_t width = buffer ? 1 : scalar_source_mark_words(in, source, wave_size);
        if (!width || width == UINT32_MAX) width = 2;
        if (width > 2) width = static_cast<uint32_t>(std::max(0, 125 - operand.value));
        for (uint32_t word = 0; word < width; ++word)
            if (test(operand.value + static_cast<int>(word)))
                return operand.value + static_cast<int>(word);
    }
    for (uint32_t word = 0; word < scalar_implicit_destination_read_width(in); ++word)
        if (test(in.dst.value + static_cast<int>(word)))
            return in.dst.value + static_cast<int>(word);
    return -1;
}

}   // namespace

int scalar_read_not_kept(const Rdna2Inst& in, const KeptWords& kept, const GuestWordValidity& guest,
                         uint32_t wave_size) {
    const int word = first_scalar_read(in, wave_size, [&](int reg) {
        const bool held = kept.scalar_words.contains(reg) || kept.pair_masks.contains(reg) ||
                          kept.pair_masks.contains(reg - 1);
        return !held && guest.defined(in, reg);
    });
    if (word >= 0 || in.fmt == Rdna2Format::SMEM || in.fmt == Rdna2Format::MIMG) return word;
    return scalar_reads_scc(in) && !kept.scc && guest.defined(in, kRelayedScc) ? kRelayedScc : -1;
}

bool reads_lost_word(const SpirvCompute& b, const RegState& state, const Rdna2Inst& in) {
    // A write in the same case takes the slot's mark away.
    if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360 &&
        in.src[1].kind == OperandKind::InlineInt) {
        const std::pair slot(in.src[0].value, in.src[1].value);
        if (state.lost_slots.contains(slot) && state.lane_slot_merge_placeholder.contains(slot))
            return true;
    }
    if (state.lost_scalars.empty()) return false;
    // Neither computes a dword here: s_getpc_b64 has no source, whatever its SRC0 field says.
    if ((in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeGetpcB64) ||
        state.pcrel_address_pcs.contains(in.pc))
        return false;
    return first_scalar_read(in, b.wave_size, [&](int reg) {
               // A token of the entry M0 is no dword, and is read as what it is or refused.
               return state.lost_scalars.contains(reg) && sreg_word_absent_unmasked(state, reg) &&
                      !state.sreg_input.contains(reg) && !state.sreg_entry_m0.contains(reg);
           }) >= 0;
}

}   // namespace prosper::gpu
