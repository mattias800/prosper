// layered_draw.cpp -- see layered_draw.hpp.
#include "gpu/execute/layered_draw.hpp"

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/ngg_draw_admission.hpp"
#include "gpu/execute/ngg_draw_candidate.hpp"
#include "gpu/pm4/vgt_shader_stages.hpp"

#include <cstdint>
#include <cstdio>

namespace prosper::gpu {
namespace {

bool several_depth_slices(const GpuState& state, const RenderState& rs) {
    if (!state.cx.count(agc::Pm4::DB_DEPTH_VIEW)) return false;
    const uint32_t view = rs.db_depth_view;
    const uint32_t first = PM4_FIELD(view, DB_DEPTH_VIEW, SLICE_START) |
                           (PM4_FIELD(view, DB_DEPTH_VIEW, SLICE_START_HI) << 11);
    const uint32_t last = PM4_FIELD(view, DB_DEPTH_VIEW, SLICE_MAX) |
                          (PM4_FIELD(view, DB_DEPTH_VIEW, SLICE_MAX_HI) << 11);
    return last > first;
}

}   // namespace

LayerChoice draw_layer_choice(const GpuState& state, const RenderState& rs,
                              const ResolvedPipelineState& pipeline) {
    const auto reg = [&](uint32_t index) {
        const auto it = state.cx.find(index);
        return it == state.cx.end() ? 0u : it->second;
    };
    if (!(reg(agc::Pm4::PA_CL_VS_OUT_CNTL) & kVsOutUseVtxRenderTargetIndx) ||
        !VgtShaderStages{reg(agc::Pm4::VGT_SHADER_STAGES_EN)}.primgen_enabled())
        return LayerChoice::None;
    bool colour = false;
    bool several = false;
    bool routable = true;
    for (uint32_t slot = 0; slot < rs.color_targets.size(); ++slot) {
        const ColorTargetState& target = rs.color_targets[slot];
        if (!((rs.cb_target_mask >> (4u * slot)) & 0xfu) || !target.base) continue;
        colour = true;
        const auto volume = color_target_volume_view(target);
        if (volume.selected_mip_depth) {
            several |= volume.slice_count > 1u;
            routable &= volume.first_slice == 0u;
        } else if (target.has_view && target.slice_max > target.slice_start) {
            several = true;
            routable = false;
        }
    }
    const bool depth_surface =
        rs.depth_read_base || rs.depth_write_base || rs.stencil_read_base || rs.stencil_write_base;
    if (depth_surface && uses_depth_stencil_attachment(pipeline) &&
        several_depth_slices(state, rs)) {
        several = true;
        routable &= !colour;
    }
    if (!several) return LayerChoice::None;
    // Beside colour the layer would have to reach a depth surface the backend binds as one slice.
    if (colour && depth_surface && depth_stencil_tests_enabled(pipeline)) routable = false;
    // The stage that makes a rectangle's fourth corner writes no layer.
    if (colour && (rs.prim_type == 7u || rs.prim_type == 17u)) routable = false;
    return routable ? LayerChoice::Routed : LayerChoice::Unroutable;
}

void report_unrouted_layer(const RenderState& rs) {
    if (!first_ngg_refusal_report(rs.es_addr, "layer-unrouted")) return;
    std::fprintf(stderr,
                 "[layer-ignored] es=0x%llx ps=0x%llx target=0x%llx prim=%u: the program chooses a "
                 "slice, no path carries it for this shape, and everything lands in slice 0\n",
                 static_cast<unsigned long long>(rs.es_addr),
                 static_cast<unsigned long long>(rs.ps_addr),
                 static_cast<unsigned long long>(rs.color0_base), rs.prim_type);
}

}   // namespace prosper::gpu
