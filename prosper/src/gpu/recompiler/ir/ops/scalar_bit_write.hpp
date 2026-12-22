// scalar_bit_write.hpp — S_BITSET0_B32 and S_BITSET1_B32 (SOP1 0x1b, 0x1d): one bit of SDST, named
// by S0[4:0], is cleared or set and the rest is kept. SCC is unchanged.
//
// They are not ScalarOpDefs: the old SDST is an operand, and finding it is the lowering's job.
#pragma once

#include "gpu/recompiler/ir/builder.hpp"

#include <cstdint>
#include <functional>

namespace prosper::gpu {
struct SpirvCompute;
}

namespace prosper::gpu::ir {

Value bitset_b32(Builder& ir, Value old, const std::function<Value()>& selector, bool set);
uint32_t emit_bitset_b32(SpirvCompute& b, uint32_t old, const std::function<uint32_t()>& selector,
                         bool set);

}   // namespace prosper::gpu::ir
