// unused_scalars.hpp -- scalar work of a program whose result nothing uses.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prosper::gpu {

// The program without the scalar work whose result reaches no use, every instruction at its place:
// such an instruction becomes s_nops, and a 64-bit move or select of which only the low word is
// used becomes its B32 form. Empty when there is none. A word without a use needs no type, and it is
// the type that such work gets wrong:
//   - SMAA's edge searches (Metaphor 0x42cea6d100, Outer Wilds 0x401ab8e300) AND an old VCC into
//     VCC once per iteration and never look at it. Silent Hill 2's 0x4840f32000 does the same with a
//     VCC_LO that holds a mask on one path and a number on another.
//   - The BVH builder that GTA V and Little Nightmares III share (0x413cf9a00, 0x4186c1f00) computes
//     the high word of a size from half of a mask and stores the low word only.
//
// For a refused program only, so that no accepted module changes.
std::vector<uint32_t> without_unused_scalars(const uint32_t* code, size_t dwords,
                                             uint32_t wave_size);

// The above on top of with_decided_branches (decided_branches.hpp). Empty when neither finds anything.
std::vector<uint32_t> reduced_program(const uint32_t* code, size_t dwords, uint32_t wave_size);

// Whether nothing reads scalar word `word` behind the instruction at `pc` before it is written again.
// False also when the program cannot answer that. Walks the whole program: for a last look before a
// refusal.
bool scalar_word_is_dead_after(const uint32_t* code, size_t dwords, uint32_t wave_size, uint32_t pc,
                               uint32_t word);

// Turns the reductions off for this process. For tests that pin what a route refuses: their small programs
// often leave the refused result unused.
void translate_programs_as_written() noexcept;

}   // namespace prosper::gpu
