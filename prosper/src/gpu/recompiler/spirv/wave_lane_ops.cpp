// Native subgroup row and BPERMUTE emission.
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <cstdint>

namespace prosper::gpu {
uint32_t SpirvCompute::subgroup_row_shr_dynamic(uint32_t value, uint32_t active, uint32_t amount,
                                                uint32_t event, uint32_t* valid_lane) {
    mark_subgroup_min16();
    const uint32_t lane = subgroup_local_id();
    const uint32_t row_lane = ibin(Op_BitwiseAnd, lane, uconst(15));
    const uint32_t in_bounds = ucmp(Op_UGreaterThanEqual, row_lane, amount);
    // Keep the shuffle index valid even for row-leading lanes. FI=0 also makes an EXEC-inactive
    // source invalid. The caller uses `valid` to preserve VDST for BOUND_CTRL=0; returning VALUE
    // here is only a safe placeholder for the disabled lane, not its architectural result.
    const uint32_t source_lane = sel(in_bounds, ibin(Op_ISub, lane, amount), lane);
    const uint32_t shifted = subgroup_shuffle(value, source_lane);
    const uint32_t source_active = subgroup_shuffle(sel(active, uconst(1), uconst(0)), source_lane);
    uint32_t valid = land(in_bounds, ucmp(Op_INotEqual, source_active, uconst(0)));
    // A lane-local graphics dispatcher can have adjacent lanes parked at distinct static DPP
    // instructions in the same common phase.  Shuffling only ACTIVE would let one instruction
    // consume a neighbour published by another instruction.  Carry the static event tag through
    // the identical shuffle and require it to match the destination lane's event.
    if (event) {
        const uint32_t source_event = subgroup_shuffle(event, source_lane);
        valid = land(valid, ucmp(Op_IEqual, source_event, event));
    }
    if (valid_lane) *valid_lane = valid;
    return sel(valid, shifted, value);
}

uint32_t SpirvCompute::subgroup_row_xor(uint32_t value, uint32_t active, uint32_t stride,
                                        uint32_t* valid_lane) {
    mark_subgroup_min16();
    const uint32_t lane = subgroup_local_id();
    const uint32_t source_lane = ibin(Op_BitwiseXor, lane, uconst(stride & 15u));
    const uint32_t rotated = subgroup_shuffle(value, source_lane);
    // FI=0 makes an EXEC-inactive source invalid. The one admitted form has BOUND_CTRL=1,
    // whose caller substitutes zero for that invalid source before V_MIN_F32.
    const uint32_t source_active = subgroup_shuffle(sel(active, uconst(1), uconst(0)), source_lane);
    const uint32_t valid = ucmp(Op_INotEqual, source_active, uconst(0));
    if (valid_lane) *valid_lane = valid;
    return sel(valid, rotated, value);
}

uint32_t SpirvCompute::ds_bpermute_b32(uint32_t address, uint32_t value, uint32_t active,
                                       uint32_t offset, uint32_t event) {
    // RDNA2 ISA 10.4.4: ADDR is a byte address and BPERMUTE gathers DATA0 backward from
    // ((ADDR + OFFSET) >> 2) & 31 within each independent 32-lane half. Addition is deliberately
    // performed before the shift so uint32 overflow and unaligned byte addresses match hardware.
    mark_subgroup_min32();
    const uint32_t lane = subgroup_local_id();
    const uint32_t selected =
        ibin(Op_BitwiseAnd, ibin(Op_ShiftRightLogical, ibin(Op_IAdd, address, offset), uconst(2)),
             uconst(31));
    const uint32_t source_lane =
        ibin(Op_BitwiseOr, ibin(Op_BitwiseAnd, lane, uconst(~31u)), selected);
    const uint32_t shuffled = subgroup_shuffle(value, source_lane);
    const uint32_t source_active = subgroup_shuffle(sel(active, uconst(1), uconst(0)), source_lane);
    uint32_t valid = ucmp(Op_INotEqual, source_active, uconst(0));
    if (event) {
        const uint32_t source_event = subgroup_shuffle(event, source_lane);
        valid = land(valid, ucmp(Op_IEqual, source_event, event));
    }
    return sel(valid, shuffled, uconst(0));
}

uint32_t SpirvCompute::ds_permute_b32(uint32_t address, uint32_t value, uint32_t active,
                                      uint32_t offset, uint32_t event) {
    // RDNA2 ISA 10.4.4: every active lane, in ascending order, writes DATA0 to the temporary of lane
    // ((ADDR + OFFSET) >> 2) & 31 of its own 32-lane half, so the highest sender wins. The temporaries
    // start at zero.
    mark_subgroup_min32();
    const uint32_t lane = subgroup_local_id();
    const uint32_t receiver = ibin(Op_ShiftRightLogical, ibin(Op_IAdd, address, offset), uconst(2));
    const uint32_t upper = native_subgroup_size == 64
                               ? ucmp(Op_UGreaterThanEqual, lane, uconst(32))
                               : 0;
    const auto lanes_where = [&](uint32_t condition) {
        const uint32_t low = native_wave_ballot_half(condition, 0);
        return upper ? sel(upper, native_wave_ballot_half(condition, 1), low) : low;
    };
    const auto bit_set = [&](uint32_t word, uint32_t bit) {
        return ucmp(Op_INotEqual, ibin(Op_BitwiseAnd, word, uconst(1u << bit)), uconst(0));
    };
    // The lanes whose receiver is this lane: one ballot per bit of the number.
    uint32_t senders = lanes_where(active);
    for (uint32_t bit = 0; bit < 5; ++bit) {
        const uint32_t set = lanes_where(bit_set(receiver, bit));
        senders = ibin(Op_BitwiseAnd, senders, sel(bit_set(lane, bit), set, iun(Op_Not, set)));
    }
    uint32_t valid = ucmp(Op_INotEqual, senders, uconst(0));
    // The highest set bit of zero is all ones. Keep the shuffle index a lane of the wave.
    const uint32_t last = ibin(Op_BitwiseAnd, find_umsb(senders), uconst(31));
    const uint32_t source_lane =
        ibin(Op_BitwiseOr, ibin(Op_BitwiseAnd, lane, uconst(~31u)), last);
    const uint32_t sent = subgroup_shuffle(value, source_lane);
    if (event)
        valid = land(valid, ucmp(Op_IEqual, subgroup_shuffle(event, source_lane), event));
    return sel(valid, sent, uconst(0));
}
}   // namespace prosper::gpu
