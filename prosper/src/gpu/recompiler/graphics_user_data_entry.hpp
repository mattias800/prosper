// graphics_user_data_entry.hpp -- what a graphics stage shell does with the draw's user SGPRs.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/resources/graphics_user_data.hpp"   // IWYU pragma: export

#include <vector>

namespace prosper::gpu {
struct RegState;
struct SpirvCompute;

// Loads each user word that `ins` reads as a value into the launch state. Emits nothing without
// the resource. Call it at the entry block, after the stage declared its buffers.
void load_graphics_user_data(SpirvCompute&, RegState&, const std::vector<Rdna2Inst>& ins,
                             const ShaderResourceTable*);
}   // namespace prosper::gpu
