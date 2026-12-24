// rdna2_populated_exec.hpp -- where a branch shows that EXEC has a lane on.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <span>
#include <unordered_set>

namespace prosper::gpu {

// The v_readfirstlane_b32 that run with some lane on, and so never take lane 0's word instead. A
// program starts that way when `at_entry`. After a write of EXEC, s_cbranch_execz not taken or
// s_cbranch_execnz taken shows it again, and so does a mask copied from EXEC while a lane was on.
std::unordered_set<uint32_t> readfirst_with_a_lane_on(std::span<const Rdna2Inst> ins,
                                                      bool at_entry);

}   // namespace prosper::gpu
