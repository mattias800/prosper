// rdna2_whole_quad_masks.cpp -- see rdna2_whole_quad_masks.hpp.
#include "gpu/recompiler/rdna2_whole_quad_masks.hpp"

#include "gpu/recompiler/rdna2_native_fragment_collectives.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/spirv/fragment_reconvergence.hpp"

namespace prosper::gpu {
namespace {

// Whether every quad of the mask is known to be all on or all off.
bool quads_are_whole(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                     uint32_t mask) {
    const Operand& source = in.src[0];
    if (source.kind == OperandKind::InlineInt) return wqm_has_exact_legacy_inline_mask_source(in);
    if (b.whole_quad_masks.contains(mask)) return true;
    if (source.value == 126) return !rs.exec_narrowed;
    const auto narrowed = rs.sreg_bool_narrowed.find(source.value);
    return narrowed != rs.sreg_bool_narrowed.end() && !narrowed->second;
}

uint32_t native_wave_quad_any(SpirvCompute& b, uint32_t mask) {
    const uint32_t lane = b.ibin(Op_BitwiseAnd, b.subgroup_local_id(), b.uconst(b.wave_size - 1));
    uint32_t word = b.native_wave_ballot_half(mask, 0);
    if (b.wave_size == 64)
        word = b.sel(b.ucmp(Op_ULessThan, lane, b.uconst(32)), word,
                     b.native_wave_ballot_half(mask, 1));
    const uint32_t first = b.ibin(Op_BitwiseAnd, lane, b.uconst(28));
    const uint32_t quad =
        b.ibin(Op_BitwiseAnd, b.ibin(Op_ShiftRightLogical, word, first), b.uconst(15));
    return b.ucmp(Op_INotEqual, quad, b.uconst(0));
}

uint32_t fragment_quad_any(SpirvCompute& b, uint32_t mask) {
    uint32_t any = b.fragment_quad_broadcast(b.t_bool, mask, 0);
    for (uint32_t lane = 1; lane < 4; ++lane)
        any = b.lor(any, b.fragment_quad_broadcast(b.t_bool, mask, lane));
    return any;
}

// `source` is within `result`. `result` is within every mask of whole quads that holds `source`: a
// quad that `result` turns on has a lane there, so all of it is there. An earlier s_wqm of a mask
// that holds `source` made such a mask too.
void relate(SpirvCompute& b, RegState& rs, uint32_t result, uint32_t source) {
    for (uint32_t holder = source, hop = 0; holder && hop < 64; ++hop) {
        if (b.whole_quad_masks.contains(holder)) {
            rs.exec_subset_of[result] = holder;
            break;
        }
        if (const auto quads = rs.exec_whole_quads_of.find(holder);
            quads != rs.exec_whole_quads_of.end() && !quads->second.empty()) {
            rs.exec_subset_of[result] = *quads->second.begin();
            break;
        }
        const auto next = rs.exec_subset_of.find(holder);
        holder = next == rs.exec_subset_of.end() ? 0u : next->second;
    }
    rs.exec_whole_quads_of[source].insert(result);
    b.whole_quad_masks.insert(result);
}

}   // namespace

uint32_t whole_quad_mask(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, uint32_t mask) {
    uint32_t result = fragment_collective_wqm(b, mask);
    if (!result) {
        if (quads_are_whole(b, rs, in, mask)) return mask;
        if (b.is_fragment && !b.is_fragment_packet() && b.loop_widens_quads) {
            // That attempt's own quad operation leaves absent lanes out.
            require_native_fragment_collectives();
        } else if (b.is_fragment && !b.is_fragment_packet()) {
            result = fragment_quad_any(b, mask);
        } else if (b.is_compute && b.native_subgroup_size == b.wave_size) {
            result = native_wave_quad_any(b, mask);
        }
    }
    if (!result) {
        b.stage_reject_pc = in.pc;
        b.stage_reject_reason = kWqmNeedsTheOtherLanes;
        return 0;
    }
    relate(b, rs, result, mask);
    return result;
}

}   // namespace prosper::gpu
