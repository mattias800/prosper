// Which raw loads take their address from a value that depends on the guest's wave.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <cstdint>
#include <vector>

namespace prosper::gpu {
// Of the SMEM loads at `pcs`, those whose base or offset may hold a word that was read across lanes
// (v_readfirstlane, v_readlane of anything but a scalar spill) or derived from a lane mask. The
// others name the same memory in every wave of a draw, so the front half can follow them.
// Only values are followed. A pointer that two paths leave different is the front half's to refuse,
// as in a program that reads no lane at all. A program this cannot follow keeps every load.
std::vector<uint32_t> rdna2_wave_dependent_loads(const std::vector<Rdna2Inst>& ins,
                                                 std::vector<uint32_t> pcs, WaveWidth width);
}   // namespace prosper::gpu
