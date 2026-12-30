// partial_wave_masks.hpp -- do a program's lane masks only name lanes that were launched?
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <vector>

namespace prosper::gpu {
struct SpirvCompute;
}

namespace prosper::gpu::dispatcher {

// A workgroup that is not a whole number of waves leaves lanes of its last wave unlaunched: EXEC
// starts with their bits clear, and a compare clears them. S_NOT, S_CSELECT -1 or S_OR_SAVEEXEC -1
// can set them, and S_BCNT1 then counts lanes this emulation has no invocation for. True if no
// instruction of the program can do that. `launched` is how many lanes the last wave has.
bool masks_name_launched_lanes_only(const std::vector<Rdna2Inst>& ins, uint32_t launched);

// Do the invocations of a Wave64 workgroup hold every bit a mask can have? recompile_compute asks
// the question above once, for the whole program: a phase between barriers sees only its own part.
bool mask_counts_exact(const SpirvCompute& b);

}   // namespace prosper::gpu::dispatcher
