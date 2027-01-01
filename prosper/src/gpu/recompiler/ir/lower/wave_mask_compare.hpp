#pragma once

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <cstdint>

namespace prosper::gpu::ir {

// For a pixel or compute instruction with two 64-bit scalar sources: a Bool, the same in every lane, that
// says whether the two lane masks differ in any lane. 0 when either source has no mask here. Compute
// without a native wave votes through workgroup memory, so there every lane of the wave must come here.
uint32_t wave_masks_differ(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in);

}   // namespace prosper::gpu::ir
