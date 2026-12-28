// S0 is a float and takes the float modifiers; S1 and S2 are plain words.
#pragma once
#include <cstdint>
#include <functional>
namespace prosper::gpu {
struct SpirvCompute;
struct RegState;
struct Rdna2Inst;
}   // namespace prosper::gpu
namespace prosper::gpu::ir {
bool lower_vop3_pack_byte(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok,
                          const std::function<uint32_t(int)>& float_source);
}   // namespace prosper::gpu::ir
