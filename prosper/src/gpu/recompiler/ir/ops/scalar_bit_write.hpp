// scalar_bit_write.hpp — S_BITSET0_B32 and S_BITSET1_B32 (SOP1 0x1b, 0x1d): one bit of SDST, named
// by S0[4:0], is cleared or set and the rest is kept. SCC is unchanged. The B64 forms (0x1c, 0x1e)
// name a bit of the pair by S0[5:0].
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


// One word of the pair: word 0 holds the bits below 32.
Value bitset_b64_word(Builder& ir, Value old, Value selector, uint32_t word, bool set);
uint32_t emit_bitset_b64_word(SpirvCompute& b, uint32_t old, uint32_t selector, uint32_t word,
                              bool set);

}   // namespace prosper::gpu::ir
