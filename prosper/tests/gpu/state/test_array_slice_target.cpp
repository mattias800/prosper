// A colour target that selects one slice of a 2D array or cube is the surface a T# selecting the
// same slice and level reads. Both decoders must name one address for it.
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/state/render_state.hpp"

#include <gtest/gtest.h>

using namespace prosper::gpu;
namespace P = prosper::agc::Pm4;

namespace {

constexpr uint64_t kBase = 0x5000000000ull;
constexpr uint32_t kSw64KbS = 9, kSw64KbRX = 27;

struct View {
    uint32_t size, max_mip, mip, slice, tile, resource_type;
};

ColorTargetState target(const View& v) {
    GpuState state;
    state.cx[P::CB_COLOR0_BASE] = static_cast<uint32_t>(kBase >> 8u);
    state.cx[P::CB_COLOR0_BASE_EXT] = static_cast<uint32_t>(kBase >> 40u);
    state.cx[P::CB_COLOR0_INFO] = (12u << P::CB_COLOR0_INFO_FORMAT_SHIFT) |   // 16_16_16_16 float
                                  (7u << P::CB_COLOR0_INFO_NUMBER_TYPE_SHIFT);
    state.cx[P::CB_COLOR0_VIEW] = v.slice | (v.slice << P::CB_COLOR0_VIEW_SLICE_MAX_SHIFT) |
                                  (v.mip << P::CB_COLOR0_VIEW_MIP_LEVEL_SHIFT);
    state.cx[P::CB_COLOR0_ATTRIB2] = (v.size - 1u) |
                                     ((v.size - 1u) << P::CB_COLOR0_ATTRIB2_MIP0_WIDTH_SHIFT) |
                                     (v.max_mip << P::CB_COLOR0_ATTRIB2_MAX_MIP_SHIFT);
    state.cx[P::CB_COLOR0_ATTRIB3] = 5u | (v.tile << P::CB_COLOR0_ATTRIB3_COLOR_SW_MODE_SHIFT) |
                                     (v.resource_type << P::CB_COLOR0_ATTRIB3_RESOURCE_TYPE_SHIFT);
    return extract_render_state(state).color_targets[0];
}

uint64_t sampled_address(const View& v) {
    DecodedImageDescriptor d;
    d.base = kBase;
    d.width = d.height = v.size;
    d.type = 13;   // 2D array
    d.base_array = v.slice;
    d.format = 71;   // 16_16_16_16 float
    d.tile_mode = v.tile;
    d.base_level = d.last_level = static_cast<uint8_t>(v.mip);
    d.max_mip = static_cast<uint8_t>(v.max_mip);
    Gen5ImageFormatInfo format;
    EXPECT_TRUE(gen5_image_format(d.format, &format));
    const DecodedImageView view = image_base_level_view(d, format);
    EXPECT_TRUE(view.supported);
    // A tail view keeps the block's address and says where the level starts inside it.
    return view.base + (view.in_mip_tail ? view.mip_offset : 0u);
}

TEST(ArraySliceTarget, IsTheSurfaceASampledSliceReads) {
    for (const uint32_t tile : {kSw64KbS, kSw64KbRX})
        for (const View shape : {View{128, 7, 0, 0, tile, 1}, View{256, 0, 0, 0, tile, 1},
                                 View{512, 9, 0, 0, tile, 1}})
            for (uint32_t slice = 0; slice < 6; ++slice)
                for (uint32_t mip = 0; mip <= shape.max_mip; ++mip) {
                    View v = shape;
                    v.slice = slice;
                    v.mip = mip;
                    EXPECT_EQ(target(v).base, sampled_address(v))
                        << v.size << " tile " << tile << " slice " << slice << " mip " << mip;
                    EXPECT_EQ(target(v).allocation_base, kBase);
                }
    // The Forgotten City's sky cube: a 64 KiB tail block and a 128 KiB level 0 per face.
    EXPECT_EQ(target({128, 7, 0, 3, kSw64KbS, 1}).base, kBase + 3 * uint64_t{0x30000} + 0x10000u);
}

TEST(ArraySliceTarget, AVolumeKeepsItsOneAddress) {
    EXPECT_EQ(target({32, 0, 0, 3, kSw64KbRX, 2}).base, kBase);
}

TEST(ArraySliceTarget, OnlyAPlacedLayerHasAPlaceInGuestMemory) {
    const auto layout = [](const View& v) { return color_target_guest_layout(target(v)); };
    EXPECT_EQ(layout({128, 7, 0, 3, kSw64KbS, 1}).block, target({128, 7, 0, 3, kSw64KbS, 1}).base);
    EXPECT_EQ(layout({128, 7, 0, 0, 3, 1}).block, 0u) << "a tile mode without a known layout";
    EXPECT_EQ(layout({128, 1, 2, 0, kSw64KbS, 1}).block, 0u) << "a level the chain does not have";
    EXPECT_EQ(layout({32, 0, 0, 0, kSw64KbRX, 2}).block, 0u) << "a volume";
    EXPECT_TRUE(layout({128, 7, 0, 3, kSw64KbS, 1}).one_of_several);
    ColorTargetState plain = target({128, 0, 0, 0, kSw64KbS, 1});
    plain.mip0_depth = 0;
    EXPECT_EQ(color_target_guest_layout(plain).block, kBase);
    EXPECT_FALSE(color_target_guest_layout(plain).one_of_several) << "a texture of its own";
}

}   // namespace
