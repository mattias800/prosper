// draw_layer_choice (layered_draw.hpp): which draws the per-vertex path may not take.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/layered_draw.hpp"

#include <gtest/gtest.h>

#include <cstdint>

using namespace prosper::gpu;
namespace P = prosper::agc::Pm4;

namespace {

constexpr uint32_t kLayerFromVertex = 0x01240000u;   // what Kena's and Stray's volume draws program

// A merged draw whose program exports the layer, into slices 0..31 of a volume.
GpuState into_volume() {
    GpuState st;
    st.cx[P::VGT_SHADER_STAGES_EN] = 0x2030u;
    st.cx[P::PA_CL_VS_OUT_CNTL] = kLayerFromVertex;
    st.cx[P::CB_TARGET_MASK] = 0xfu;
    st.cx[P::CB_COLOR0_BASE] = 0x30u;
    st.cx[P::CB_COLOR0_ATTRIB3] = (2u << P::CB_COLOR0_ATTRIB3_RESOURCE_TYPE_SHIFT) | 31u;
    st.cx[P::CB_COLOR0_VIEW] = 31u << 13;
    return st;
}

void attach_depth(GpuState& st, uint32_t view) {
    st.cx[P::DB_Z_READ_BASE] = st.cx[P::DB_Z_WRITE_BASE] = 0x1000u;
    st.cx[P::DB_DEPTH_VIEW] = view;
    st.cx[P::DB_DEPTH_CONTROL] = (1u << P::DB_DEPTH_CONTROL_Z_ENABLE_SHIFT) |
                                 (1u << P::DB_DEPTH_CONTROL_Z_WRITE_ENABLE_SHIFT);
}

LayerChoice choice(const GpuState& st) {
    const RenderState rs = extract_render_state(st);
    return draw_layer_choice(st, rs, resolve_pipeline_state(rs));
}

TEST(LayeredDraw, AProgramThatExportsTheLayerIntoSeveralSlicesChooses) {
    EXPECT_EQ(choice(into_volume()), LayerChoice::Routed);
}

// Shapes the merged path refuses keep the per-vertex path: their program may name slice 0 only, and
// then the draw is right as it is.
TEST(LayeredDraw, AShapeNoPathRoutesIsNamedAndNotTaken) {
    GpuState array = into_volume();
    array.cx[P::CB_COLOR0_ATTRIB3] = 1u << P::CB_COLOR0_ATTRIB3_RESOURCE_TYPE_SHIFT;
    EXPECT_EQ(choice(array), LayerChoice::Unroutable) << "a 2D array view of 32 slices";
    GpuState inner = into_volume();
    inner.cx[P::CB_COLOR0_VIEW] = 4u | (31u << 13);
    EXPECT_EQ(choice(inner), LayerChoice::Unroutable) << "a view that starts inside the volume";
    GpuState rect = into_volume();
    rect.uc[P::VGT_PRIMITIVE_TYPE] = 17u;
    EXPECT_EQ(choice(rect), LayerChoice::Unroutable) << "a rectangle list";
    GpuState beside_depth = into_volume();
    attach_depth(beside_depth, 0u);
    EXPECT_EQ(choice(beside_depth), LayerChoice::Unroutable) << "a volume beside tested depth";
}

TEST(LayeredDraw, NothingToChooseWithoutTheExportOrWithOneSlice) {
    GpuState fixed = into_volume();
    fixed.cx[P::PA_CL_VS_OUT_CNTL] = 0u;
    EXPECT_EQ(choice(fixed), LayerChoice::None) << "the layer is no output of the program";
    GpuState one = into_volume();
    one.cx[P::CB_COLOR0_VIEW] = 0u;
    EXPECT_EQ(choice(one), LayerChoice::None) << "one slice in view";
    GpuState legacy = into_volume();
    legacy.cx[P::VGT_SHADER_STAGES_EN] = 0u;
    EXPECT_EQ(choice(legacy), LayerChoice::None)
        << "no primitive generation: no other path to send it to";
}

TEST(LayeredDraw, AnUnwrittenTargetSaysNothing) {
    GpuState masked = into_volume();
    masked.cx[P::CB_TARGET_MASK] = 0u;
    EXPECT_EQ(choice(masked), LayerChoice::None) << "a volume left bound from an earlier draw";
}

TEST(LayeredDraw, ABoundDepthArrayCounts) {
    GpuState depth = into_volume();
    depth.cx[P::CB_TARGET_MASK] = 0u;
    attach_depth(depth, 5u << 13);
    EXPECT_EQ(choice(depth), LayerChoice::Routed) << "the six faces of a shadow cube";
    GpuState with_colour = depth;
    with_colour.cx[P::CB_TARGET_MASK] = 0xfu;
    with_colour.cx[P::CB_COLOR0_VIEW] = 0u;
    EXPECT_EQ(choice(with_colour), LayerChoice::Unroutable) << "one colour slice beside the array";
    GpuState off = depth;
    off.cx[P::DB_DEPTH_CONTROL] = 0u;
    EXPECT_EQ(choice(off), LayerChoice::None)
        << "a depth array nothing tests or writes is not attached";
}

}   // namespace
