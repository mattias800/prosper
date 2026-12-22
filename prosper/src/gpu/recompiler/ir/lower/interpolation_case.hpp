// interpolation_case.hpp — VINTRP. There is no arithmetic here to define in ops/: Vulkan's rasterizer
// has already interpolated the varying an instruction reads, so P1 is a no-op and P2 imports the
// finished value (#5301).
#pragma once

namespace prosper::gpu {
struct SpirvCompute;
struct RegState;
struct Rdna2Inst;
}   // namespace prosper::gpu

namespace prosper::gpu::ir {
bool lower_interpolation(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok);
}   // namespace prosper::gpu::ir
