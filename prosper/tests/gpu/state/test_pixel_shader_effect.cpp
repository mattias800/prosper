// #5609: which draws can do without the pixel shader the guest left bound.
#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/state/pixel_shader_effect.hpp"

#include <gtest/gtest.h>

using namespace prosper::gpu;
namespace P = prosper::agc::Pm4;

namespace {
GpuState depth_only() {
    GpuState state;
    state.cx[P::CB_TARGET_MASK] = 0;
    state.cx[P::CB_SHADER_MASK] = 0xf;
    state.cx[P::DB_SHADER_CONTROL] = 0;
    return state;
}
} // namespace

TEST(PixelShaderEffect, NoColourAndNoReasonToRunMeansNoEffect) {
    EXPECT_TRUE(pixel_shader_cannot_affect_draw(depth_only()));

    // Targets that are bound but that the exports do not reach are not written either.
    auto disjoint = depth_only();
    disjoint.cx[P::CB_TARGET_MASK] = 0xf0;
    EXPECT_TRUE(pixel_shader_cannot_affect_draw(disjoint));

    auto coloured = depth_only();
    coloured.cx[P::CB_TARGET_MASK] = 0x1;
    EXPECT_FALSE(pixel_shader_cannot_affect_draw(coloured));
    // AGC's metadata helpers inherit the masks too, and write no colour all the same.
    EXPECT_TRUE(pixel_shader_cannot_affect_draw(coloured, true));
    coloured.cx[P::DB_SHADER_CONTROL] = 0x40;
    EXPECT_FALSE(pixel_shader_cannot_affect_draw(coloured, true));
}

TEST(PixelShaderEffect, EveryOtherControlBitIsAReasonToRunIt) {
    // Z_ORDER, ALPHA_TO_MASK_DISABLE, DEPTH_BEFORE_SHADER, CONSERVATIVE_Z_EXPORT, DUAL_QUAD_DISABLE.
    constexpr uint32_t without_effect = 0x30u | 0x800u | 0x1000u | 0x6000u | 0x8000u;
    for (uint32_t bit = 0; bit < 32; ++bit) {
        auto state = depth_only();
        state.cx[P::DB_SHADER_CONTROL] = 1u << bit;
        EXPECT_EQ(pixel_shader_cannot_affect_draw(state), ((without_effect >> bit) & 1u) != 0)
            << "bit " << bit;
    }
}

TEST(PixelShaderEffect, AlphaToCoverageNeedsTheExportedAlpha) {
    auto state = depth_only();
    state.cx[P::DB_ALPHA_TO_MASK] = 1;
    EXPECT_FALSE(pixel_shader_cannot_affect_draw(state));
    state.cx[P::DB_SHADER_CONTROL] = 0x800u;
    EXPECT_TRUE(pixel_shader_cannot_affect_draw(state));
}

TEST(PixelShaderEffect, ARegisterTheGuestNeverWroteProvesNothing) {
    for (const uint32_t missing : {P::CB_TARGET_MASK, P::DB_SHADER_CONTROL}) {
        auto state = depth_only();
        state.cx.erase(missing);
        EXPECT_FALSE(pixel_shader_cannot_affect_draw(state)) << missing;
    }
    auto state = depth_only();
    state.cx.erase(P::CB_SHADER_MASK);
    EXPECT_TRUE(pixel_shader_cannot_affect_draw(state));
}
