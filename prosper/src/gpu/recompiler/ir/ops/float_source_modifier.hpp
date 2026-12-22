// ABS and NEG of a floating-point source: changes of the sign bit, ABS first.
// Every other bit is kept, so a zero gets its sign and a NaN or a subnormal its payload.
#pragma once
#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/ir.hpp"
#include <cstdint>
namespace prosper::gpu {
struct SpirvCompute;
}
namespace prosper::gpu::ir {
// `bits` is one binary32 word.
Value build_f32_source(Builder& ir, Value bits, bool absolute, bool negate);
// `bits` is one binary16 value in [15:0], with zeros above it.
Value build_f16_source(Builder& ir, Value bits, bool absolute, bool negate);
// Both return `bits` itself and emit nothing when no modifier is set.
uint32_t emit_f32_source(SpirvCompute& b, uint32_t bits, bool absolute, bool negate);
uint32_t emit_f16_source(SpirvCompute& b, uint32_t bits, bool absolute, bool negate);
}   // namespace prosper::gpu::ir
