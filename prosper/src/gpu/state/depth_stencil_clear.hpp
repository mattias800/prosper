// depth_stencil_clear.hpp -- what a draw with a DB_RENDER_CONTROL clear bit writes.
//
// The guest clears a depth/stencil surface by drawing a rectangle with DEPTH_CLEAR_ENABLE or
// STENCIL_CLEAR_ENABLE set. The bit replaces the VALUE of the draw's depth or stencil writes with
// DB_DEPTH_CLEAR or DB_STENCIL_CLEAR. It creates no writes: a draw with its write path disabled stays
// inert (Blue Prince samples a shadow plane right after such a draw, #1287), and samples the
// rectangle does not cover keep their contents.
//
// Evidence: AGC's own ClearDepthStencilView, captured in Sonic Frontiers. It resets the context
// registers and draws a rectangle at clip z 0 under the OpenGL clip convention, which is depth 0.5,
// with DB_DEPTH_CLEAR = 0. Its stencil half replaces with 0xff while DB_STENCIL_CLEAR is 0.
#pragma once

#include "gpu/state/render_state.hpp"

#include <cstdint>

namespace prosper::gpu {

inline constexpr uint32_t kCompareAlways = 7;   // VK_COMPARE_OP_ALWAYS
inline constexpr uint32_t kStencilReplace = 2;   // VK_STENCIL_OP_REPLACE

// Clears use compare ALWAYS. With another compare the draw still has to test its own depth, which
// Vulkan cannot separate from the depth it writes, so such a draw stays an ordinary one.
constexpr bool depth_clear_effective(bool clear_enabled, bool test_enabled, bool write_enabled,
                                     uint32_t compare_op) {
    return clear_enabled && test_enabled && write_enabled && compare_op == kCompareAlways;
}

inline bool draw_clears_depth(const ResolvedPipelineState& ps) {
    return depth_clear_effective(ps.depth_clear_enable, ps.depth_test_enable, ps.depth_write_enable,
                                 ps.depth_compare_op);
}

// The depth such a draw writes. DB_DEPTH_CLEAR is 0 after a context reset, so a guest that never
// wrote it clears to 0; the resolved default in depth_clear_value is a guess for a first use of a
// surface instead. Kept inside the range a Vulkan viewport takes; a NaN becomes 0.
inline float drawn_depth_clear(const ResolvedPipelineState& ps) {
    if (!ps.has_depth_clear || !(ps.depth_clear_value > 0.0f)) return 0.0f;
    return ps.depth_clear_value < 1.0f ? ps.depth_clear_value : 1.0f;
}

constexpr bool stencil_clear_effective(bool clear_enabled, bool stencil_enabled,
                                       uint32_t write_mask_front, uint32_t write_mask_back) {
    return clear_enabled && stencil_enabled && ((write_mask_front | write_mask_back) != 0u);
}

inline bool draw_clears_stencil(const ResolvedPipelineState& ps) {
    return stencil_clear_effective(ps.stencil_clear_enable, ps.stencil_enable,
                                   ps.stencil_write_mask[0], ps.stencil_write_mask[1]);
}

inline bool stencil_face_replaces(const ResolvedPipelineState& ps, int face) {
    return ps.stencil_pass_op[face] == kStencilReplace ||
           ps.stencil_fail_op[face] == kStencilReplace ||
           ps.stencil_depth_fail_op[face] == kStencilReplace;
}

// The Vulkan stencil reference of one face. AMD has a compare reference (STENCILTESTVAL) and a value
// for REPLACE (STENCILOPVAL); Vulkan has one for both, and a draw that replaces usually compares
// ALWAYS (PPSA02664's UI, #270).
inline uint32_t stencil_face_reference(const ResolvedPipelineState& ps, int face) {
    if (!stencil_face_replaces(ps, face)) return ps.stencil_ref[face];
    if (draw_clears_stencil(ps) && ps.stencil_compare_op[face] == kCompareAlways)
        return ps.stencil_clear_value;
    return ps.stencil_op_val[face];
}

}   // namespace prosper::gpu
