// A branch over more than a branch can reach.
//
// S_BRANCH takes a signed 16-bit distance in dwords. Across more than 32767 of them the compiler makes the
// address of the target and jumps to it (007 First Light's 35,376-dword lighting program):
//
//     s_getpc_b64   pair
//     s_add_u32     pair.lo, pair.lo, distance in bytes from here behind the s_getpc
//     s_addc_u32    pair.hi, pair.hi, its sign
//     s_swappc_b64  null, pair          (or s_setpc_b64 pair)
//
// Nothing about it depends on a value that is not in the text. It is given to everybody who reads the
// decoded program as what it is: the last instruction as an S_BRANCH with that distance, at its own pc, and
// the three before it as S_NOP.
#pragma once

#include <cstddef>
#include <vector>

namespace prosper::gpu {
struct Rdna2Inst;

// Rewrites those of the program that begins at `first`. One whose target is no instruction of it, that is
// entered in the middle, or whose register pair may still be read afterwards stays as it is.
void resolve_far_jumps(std::vector<Rdna2Inst>& ins, size_t first);

}   // namespace prosper::gpu
