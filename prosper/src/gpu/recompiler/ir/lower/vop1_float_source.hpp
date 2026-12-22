// VOP1 ABS and NEG, at their position in the pipeline: before conversion and before any half select.
#pragma once
#include <cstdint>
namespace prosper::gpu {
struct SpirvCompute;
struct Rdna2Inst;
}   // namespace prosper::gpu
namespace prosper::gpu::ir {
// Replaces `a` by the modified source. False, with a reject reason set, when the instruction carries
// a modifier its source type does not have.
bool lower_vop1_float_source(SpirvCompute& b, const Rdna2Inst& in, uint32_t& a);
}   // namespace prosper::gpu::ir
