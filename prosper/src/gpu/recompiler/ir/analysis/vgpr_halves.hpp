// vgpr_halves.hpp -- which half of a VGPR an instruction writes (state_words.hpp: kVgprHalves).
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>

namespace prosper::gpu::ir::analysis {

// 0 or 1 when the instruction replaces exactly the low or the high 16 bits of its destination VGPR
// in every lane of EXEC and reads no bit of the old word; -1 for every other instruction.
int written_half(const Rdna2Inst& in);

// 0 or 1 when source `k` is taken from the low or the high 16 bits of its VGPR alone, else -1.
int read_half(const Rdna2Inst& in, uint32_t k);

}   // namespace prosper::gpu::ir::analysis
