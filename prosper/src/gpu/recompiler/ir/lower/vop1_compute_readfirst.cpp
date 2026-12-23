// See vop1_compute_readfirst.hpp. RDNA2 ISA 70648, VOP1 opcode 2.
#include "gpu/recompiler/ir/lower/vop1_compute_readfirst.hpp"

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu::ir {
namespace {

// The lowest lane of the guest mask, or 0. An invocation that is absent here -- it left through a
// guard or a loop exit -- has guest EXEC clear, so a ballot over the present ones misses none.
// CONFIDENCE: MED for an empty mask while lane 0 is absent: hardware still reads lane 0, and here
// the value is undefined. No lane of that wave can write a vector register with it.
uint32_t lowest_lane(SpirvCompute& b, uint32_t mask) {
    const uint32_t zero = b.uconst(0);
    const uint32_t low = b.native_wave_ballot_half(mask, 0);
    uint32_t otherwise = zero;
    if (b.wave_size == 64) {
        const uint32_t high = b.native_wave_ballot_half(mask, 1);
        otherwise = b.sel(b.ucmp(Op_INotEqual, high, zero),
                          b.ibin(Op_IAdd, b.find_ilsb(high), b.uconst(32)), zero);
    }
    return b.sel(b.ucmp(Op_INotEqual, low, zero), b.find_ilsb(low), otherwise);
}

}   // namespace

bool native_compute_takes_first_lane(const SpirvCompute& b, uint32_t pc) {
    return b.is_compute && !b.ngg_one_lane && b.native_subgroup_size &&
           b.native_subgroup_size == b.wave_size && !b.linearized_waterfall_reads.contains(pc);
}

uint32_t native_compute_readfirst(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                                  uint32_t source) {
    if (!native_compute_takes_first_lane(b, in.pc) || !source || !rs.exec) return 0;
    if (b.wave_size == 64)
        b.mark_subgroup_min64();
    else
        b.mark_subgroup_min32();
    return b.subgroup_shuffle(source, lowest_lane(b, rs.exec));
}

}   // namespace prosper::gpu::ir
