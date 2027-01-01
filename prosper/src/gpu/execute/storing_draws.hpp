#pragma once
// Draws that show nothing, whose vertex program stores to memory (gpu/recompiler/vertex_store_program).

#include "gpu/pm4/command_processor.hpp"

#include <cstdint>

namespace prosper::gpu {
struct AgcShaderHeader;

// Takes each such draw out of `submit` and puts a dispatch with the same effect at its place in the
// order. What cannot be converted stays, and is counted as a lost draw with its reason.
// PROSPER_NO_STORING_DRAWS=1 leaves all of them, as before.
void run_storing_draws_as_dispatches(GpuState& submit);

// The header of a program made here, which no guest registered; null for any other address.
const AgcShaderHeader* storing_draw_header(uint64_t code_addr);

}   // namespace prosper::gpu
