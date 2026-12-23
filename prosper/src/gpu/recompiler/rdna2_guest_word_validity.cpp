// rdna2_guest_word_validity.cpp -- see rdna2_guest_word_validity.hpp.
#include "gpu/recompiler/rdna2_guest_word_validity.hpp"

#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"
#include "gpu/recompiler/rdna2_spilled_mask_halves.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>

namespace prosper::gpu {

int scalar_read_not_kept(const Rdna2Inst& in, const KeptWords& kept, const GuestWordValidity& guest,
                         uint32_t wave_size) {
    // Scalar memory and image instructions name descriptors, which the resource table supplies.
    if (in.fmt == Rdna2Format::SMEM || in.fmt == Rdna2Format::MIMG) return -1;
    const auto lost = [&](int word) {
        const bool held = kept.scalar_words.contains(word) || kept.pair_masks.contains(word) ||
                          kept.pair_masks.contains(word - 1);
        return !held && guest.defined(in, word);
    };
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
            if (lost(operand.value + static_cast<int>(word)))
                return operand.value + static_cast<int>(word);
    }
    for (uint32_t word = 0; word < scalar_implicit_destination_read_width(in); ++word)
        if (lost(in.dst.value + static_cast<int>(word)))
            return in.dst.value + static_cast<int>(word);
    return scalar_reads_scc(in) && !kept.scc && guest.defined(in, kRelayedScc) ? kRelayedScc : -1;
}

}   // namespace prosper::gpu
