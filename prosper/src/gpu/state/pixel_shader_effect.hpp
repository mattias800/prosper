#pragma once

#include <cstdint>

namespace prosper::gpu {
struct GpuState;

// Whether the draw's own registers say that its pixel shader cannot change anything: no colour is
// written, and DB_SHADER_CONTROL names no depth, stencil or coverage export, no discard and no
// reason to run the shader for its side effects.
//
// The guest leaves whatever pixel shader was bound last on such a draw (depth and stencil clears,
// depth prepasses), so the bound address may name a program it has already freed (#5609). A register
// the guest never wrote proves nothing, and the answer is then false.
//
// `colour_discarded`: the caller already knows that this draw writes no colour whatever the masks
// say (AGC's metadata helpers).
bool pixel_shader_cannot_affect_draw(const GpuState& state, bool colour_discarded = false);

// Names each pixel shader left out this way once in the log (32 lines at most), because a capture
// of the draw holds the null program and not the guest's.
void report_unused_pixel_shader(uint64_t pixel_shader, uint64_t vertex_shader,
                                uint32_t db_shader_control);

// The program prosper runs for such a draw: a null export and an end.
struct NullPixelShader {
    uint64_t address;
    uint32_t dwords;
};
NullPixelShader null_pixel_shader();
}   // namespace prosper::gpu
