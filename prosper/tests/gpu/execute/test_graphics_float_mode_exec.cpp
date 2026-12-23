// The launch FLOAT_MODE decides what a vertex and a pixel shader's arithmetic answers, on the
// executing device. Each program runs every operation and compares it with the answer of one mode;
// red says that the vertex shader agreed, green that the pixel shader did.
#include "fixtures/float_mode_cases.hpp"
#include "fixtures/render_runner.h"
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
using namespace prosper::gpu;
namespace modes = prosper::test::float_mode;
using Words = std::vector<uint32_t>;
constexpr uint32_t kSize = 16;

// v20 = 1.0 when every operation gives the answer for `expected`, else 0. v10 holds 0, which the
// compiler does not know, so nothing here is a constant to fold.
void append_checks(Words& code, uint32_t expected) {
    code.push_back(0x7e2802f2u);   // v_mov_b32 v20, 1.0
    code.push_back(0x7e2a0280u);   // v_mov_b32 v21, 0
    for (const auto& c : modes::cases()) {
        code.insert(code.end(), {0x381614ffu, c.a});   // v_or_b32 v11, a, v10
        code.insert(code.end(), {0x381814ffu, c.b});   // v_or_b32 v12, b, v10
        code.push_back(0x7e1a0280u);   // v_mov_b32 v13, 0: a half operation keeps the upper half
        code.push_back(modes::word(c, 13, 11, 12));
        code.insert(code.end(), {0x7d841affu, modes::answer(c, expected)});   // v_cmp_eq_u32 v13
        code.push_back(0x02282915u);   // v_cndmask_b32 v20, v21, v20, vcc
    }
}

Words vertex_module(uint32_t mode, uint32_t expected) {
    Words code{0x2c14009fu,   // v_lshrrev_b32 v10, 31, v0: 0, v0 is the vertex index
               0x36020081u, 0x2c040081u, 0x7e020d01u, 0x7e040d02u, 0x7e0a02f6u,
               0x7e0c02f2u, 0x10020b01u, 0x08020d01u, 0x10040b02u, 0x08040d02u,
               0x7e060280u, 0x7e0802f2u, 0xf80000cfu, 0x04030201u};   // a covering triangle
    append_checks(code, expected);
    code.insert(code.end(), {0xf800020fu, 0x14141414u, 0xbf810000u});   // exp param0 v20
    return recompile_vertex(code.data(), code.size(), nullptr, nullptr, false, 0,
                            {RecompileDiagnosticStage::Vertex, 0}, {},
                            GraphicsFloatMode{true, uint8_t(mode)});
}
Words pixel_module(uint32_t mode, uint32_t expected) {
    Words code{0xc8580000u, 0xc8590001u,   // v_interp_p1/p2_f32 v22, attr0.x
               0x7e140f16u,   // v_cvt_u32_f32 v10, v22: 0 or 1
               0x2c141481u};   // v_lshrrev_b32 v10, 1, v10: 0
    append_checks(code, expected);
    code.insert(code.end(), {0x7e2e02f2u, 0xf800180fu, 0x17151416u, 0xbf810000u});
    return recompile_fragment(code.data(), code.size(), nullptr, nullptr, UINT32_MAX, nullptr,
                              false, {RecompileDiagnosticStage::Fragment, 0},
                              FragmentFloatMode{true, uint8_t(mode)});
}
// Red, green of the pixel in the middle.
struct Verdict {
    int vertex = -1, pixel = -1;
};
Verdict draw(uint32_t mode, uint32_t expected) {
    const auto vertex = vertex_module(mode, expected), pixel = pixel_module(mode, expected);
    if (vertex.empty() || pixel.empty()) return {};
    const auto image = prosper::test::render_triangle_rgba(vertex, pixel, kSize, kSize);
    if (image.size() != size_t{kSize} * kSize * 4) return {};
    const size_t at = (size_t{kSize} / 2 * kSize + kSize / 2) * 4;
    return {image[at], image[at + 1]};
}
}   // namespace

TEST(GraphicsFloatMode, BothStagesFollowTheirModeAndNoOther) {
    prosper::test::render_vk_ctx();   // creates the device, which publishes its float controls
    const uint32_t support = published_float_mode_support();
    size_t realized = 0;
    for (const uint32_t mode : {0x00u, 0xc0u, 0x30u, 0xf0u, 0x03u, 0x0cu, 0xcfu, 0xffu}) {
        if (!plan_float_mode({true, uint8_t(mode), true, true, !(support & kFloatConvert16)},
                             support)
                 .missing.empty())
            continue;
        ++realized;
        const auto same = draw(mode, mode);
        EXPECT_EQ(same.vertex, 255) << "mode 0x" << std::hex << mode;
        EXPECT_EQ(same.pixel, 255) << "mode 0x" << std::hex << mode;
        // The same program holds the arithmetic against the answers of another mode, one field away.
        for (const uint32_t field : {0x03u, 0x0cu, 0x30u, 0xc0u}) {
            const auto other = draw(mode, mode ^ field);
            EXPECT_EQ(other.vertex, 0) << std::hex << mode << " against " << (mode ^ field);
            EXPECT_EQ(other.pixel, 0) << std::hex << mode << " against " << (mode ^ field);
        }
    }
    if (!realized) GTEST_SKIP() << "this device can declare none of these modes";
}

// A module from another device's capture: it computes half floats, and this device has no
// shaderFloat16. The renderer must not hand it to the driver.
TEST(GraphicsFloatMode, AStoredHalfModuleIsRefusedWhereTheDeviceHasNoFloat16) {
    const auto& device = prosper::test::render_vk_ctx();
    const uint32_t support = published_float_mode_support();
    if (!(support & kFloatConvert16)) GTEST_SKIP() << "this device makes no such module";
    const Words module = pixel_module(0xc0, 0xc0);
    ASSERT_FALSE(module.empty());
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = module.size() * sizeof(uint32_t);
    info.pCode = module.data();
    const auto create = [&](uint32_t published) {
        reset_float_mode_support_for_test();
        publish_float_mode_support(published);
        VkShaderModule out = VK_NULL_HANDLE;
        const VkResult result =
            prosper::test::create_render_shader_module_checked(device.dev, info, &out);
        if (out) vkDestroyShaderModule(device.dev, out, nullptr);
        return result;
    };
    EXPECT_EQ(create(support & ~kFloatConvert16), VK_ERROR_FEATURE_NOT_PRESENT);
    EXPECT_EQ(create(support), VK_SUCCESS);
}
