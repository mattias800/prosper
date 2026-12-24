// unused_scalars.hpp -- scalar instructions of a compute program that work for themselves only.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"

#include <optional>
#include <vector>

namespace prosper::gpu::dispatcher {

// `ins` with every scalar instruction that updates a word in place, in a loop, for no other use
// replaced by an s_nop of the same length; nullopt when there is none. A compiler removes a result
// that nothing reads and keeps one that a loop feeds back: Silent Hill 2's compute program
// 0x4840f32000 ANDs VCC_LO, which holds a mask on one path and a number on another, into itself once
// per iteration and never looks at it. Without the instruction the word needs no type.
//
// For a refused program only: the proofs that compare the stream with the guest's own words do not
// recognize it afterwards. And only for a whole program: a region that something follows may leave
// its words to it.
std::optional<std::vector<Rdna2Inst>> without_unused_scalars(const std::vector<Rdna2Inst>& ins,
                                                             uint32_t wave_size);

}   // namespace prosper::gpu::dispatcher
