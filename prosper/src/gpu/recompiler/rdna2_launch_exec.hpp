// rdna2_launch_exec.hpp -- where EXEC is known to hold every lane a vertex program was launched with.
//
// The dispatcher reloads EXEC at each case and then calls it narrowed, also where the program has
// just put its launch mask back. A vertex export needs every vertex, so it asks here.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <span>
#include <unordered_set>

namespace prosper::gpu {

// The pcs of the exports that run under the launch mask on every way to them: the EXEC of the first
// instruction, or an NGG program's own `s_lshr_b64 exec, -1, n`, which enables its n vertices.
// Copies through scalar pairs and VCC are followed.
std::unordered_set<uint32_t> exports_under_launch_exec(std::span<const Rdna2Inst> ins,
                                                       uint32_t wave_size);

}   // namespace prosper::gpu
