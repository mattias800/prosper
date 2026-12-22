// vector_mask_count.hpp — V_MBCNT_LO/HI_U32_B32 over a mask WORD (AMD 70648 12.12, ops 869/870):
// S1 plus the number of set bits of S0 below this lane, in the low or high half of the wave.
//
// Only the forms whose mask is data live here. A mask held one bit per lane (EXEC, VCC, a saved
// mask) is counted by the wave services, because peers contribute the bits.
#pragma once

#include "gpu/recompiler/ir/builder.hpp"

#include <cstdint>
#include <functional>

namespace prosper::gpu {
struct SpirvCompute;
}

namespace prosper::gpu::ir {

// S0 = -1: min(lane, 32) for LO, max(lane - 32, 0) for HI. `lane` is below the wave size.
Value mbcnt_all_ones(Builder& ir, Value lane, const std::function<Value()>& accumulator, bool lo);
// Any mask word. Explicit bits count even when their lanes are inactive.
Value mbcnt_word(Builder& ir, Value mask, Value accumulator, Value lane, bool lo);

uint32_t emit_mbcnt_all_ones(SpirvCompute& b, uint32_t lane,
                             const std::function<uint32_t()>& accumulator, bool lo);
uint32_t emit_mbcnt_word(SpirvCompute& b, uint32_t mask, uint32_t accumulator, uint32_t lane,
                         bool lo);

}   // namespace prosper::gpu::ir
