// layered_draw.hpp -- does a draw's program decide which slice of its target each primitive lands in?
//
// PA_CL_VS_OUT_CNTL.USE_VTX_RENDER_TARGET_INDX makes the layer a word the program exports (POS1.z).
// The per-vertex path has no such word: it drew every primitive of such a draw into slice 0 and said
// nothing. A colour grading table then had one slice of thirty-two, and the other thirty-one kept
// whatever the memory held (Stray). The merged-NGG path routes the layer, so it takes these draws.
#pragma once

namespace prosper::gpu {

struct GpuState;
struct RenderState;
struct ResolvedPipelineState;

enum class LayerChoice : unsigned char {
    None,   // the program exports no layer, or every target it reaches has one slice
    Routed,   // the merged-NGG path carries the layer for this shape: the per-vertex path must not
    Unroutable,   // no path carries it (a 2D array, slices not from 0, depth beside it): all in slice 0
};

// For the colour targets the draw writes and the depth surface attached to it.
LayerChoice draw_layer_choice(const GpuState& state, const RenderState& rs,
                              const ResolvedPipelineState& pipeline);

// Names an Unroutable draw's program in the log, once per program, at most 32.
void report_unrouted_layer(const RenderState& rs);

}   // namespace prosper::gpu
