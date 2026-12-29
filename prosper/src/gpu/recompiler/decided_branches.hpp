// decided_branches.hpp -- branches of a program whose outcome an earlier branch has settled.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prosper::gpu {

// The program with each branch on SCC that can go only one way turned into S_BRANCH or S_NOP, every
// instruction at its place. Empty when there is none.
//
// A shader with many options asks for the same one again and again: the compiler repeats
// `s_cmp_eq_u32 0, s4; s_cbranch_scc1` on a path that an earlier one already sent the wave down
// because s4 is not 0. Taken at its word, the second branch leads to code that reads registers nobody
// wrote on the way (Resident Evil Requiem 0x211146cc00). No wave goes there.
//
// For a refused program only, so that no accepted module changes.
std::vector<uint32_t> with_decided_branches(const uint32_t* code, size_t dwords);

}   // namespace prosper::gpu
