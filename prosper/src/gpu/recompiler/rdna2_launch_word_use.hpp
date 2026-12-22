#pragma once
// Which bits of a launch VGPR a program can read before replacing it (#5518).
//
// ANCILLARY packs several fields into one word and this backend binds only some of them. Whether
// that matters is a question about the program: one that extracts only bound bits observes exactly
// the word hardware loads, one that reads anything else does not.
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <vector>

namespace prosper::gpu {

// The union of the bits every possible read of the entry value of `vgpr` observes. Conservative:
// a constant V_BFE_U32, V_AND_B32 or V_LSHRREV_B32 names its bits, every other read is all 32, and
// a write replaces the word only where it is complete for every launched lane. Control flow the
// decoded branches do not describe answers all 32.
uint32_t launch_word_bits_read(const std::vector<Rdna2Inst>& instructions, uint32_t vgpr,
                               uint32_t wave_size);

}   // namespace prosper::gpu
