#pragma once
// A tessellated draw's hull program and registers, in the log and beside the other refused programs.
// Diagnostic only: prosper has no hull stage yet (#5789), and what one needs is in these.
#include <cstdint>

namespace prosper::gpu {
struct GpuState;
// Once per hull program of a draw that `es_address` evaluates; null `hs_address` says nothing.
void note_hull_stage(const GpuState& state, uint64_t hs_address, uint64_t es_address);
}   // namespace prosper::gpu
