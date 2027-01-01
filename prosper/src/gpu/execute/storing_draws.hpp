#pragma once
// Draws that show nothing, but a program of theirs stores to memory. A vertex program becomes a
// dispatch (gpu/recompiler/vertex_store_program). For a pixel program the draw is drawn, without a
// target: Unreal Engine 5 compresses the surface cache of its lighting that way.

#include "gpu/pm4/command_processor.hpp"

#include <cstdint>

namespace prosper::gpu {
struct AgcShaderHeader;
struct RenderState;

// Takes each such draw out of `submit` and puts a dispatch with the same effect at its place in the
// order, and marks those whose pixel program stores. What cannot be converted stays, and is counted as a lost draw with its reason.
// PROSPER_NO_STORING_DRAWS=1 leaves all of them, as before.
void run_storing_draws_as_dispatches(GpuState& submit);

// The registers of a draw marked that way without the targets that earlier draws left in them. It covers
// its scissor rectangle, which takes the place of a target's extent; false if that is not known.
bool draw_without_targets(RenderState& render);

// The header of a program made here, which no guest registered; null for any other address.
const AgcShaderHeader* storing_draw_header(uint64_t code_addr);

}   // namespace prosper::gpu
