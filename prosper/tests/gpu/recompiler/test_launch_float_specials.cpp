// DX10_CLAMP and IEEE_MODE of the producing launch reach the compiler of every stage, and the
// vertex launch's DX10_CLAMP=0 survives the shader key, a capture and a refused-shader record.
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/diagnostics/refused_graphics_inputs.hpp"
#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include "gpu/execute/shader_cache_internal.hpp"
#include "gpu/recompiler/graphics_float_mode.hpp"
#include "gpu/recompiler/ngg_subgroup_shell.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "fixtures/test_scratch.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

constexpr GraphicsFloatMode kUsual{true, 0xc0, false};
constexpr GraphicsFloatMode kIeee{true, 0xc0, true};
constexpr GraphicsFloatMode kNanPasses{true, 0xc0, false, {}, true};

// v2 = V_MAX_F32(3.25, 1.0) or clamp(3.25 + 1.0), exported as a position or a colour.
Words program(bool clamp, bool pixel, bool ngg = false) {
    Words code;
    if (ngg) code = {0xbefe04c1u};   // s_mov_b64 exec, -1
    code.insert(code.end(), {0x7e0002ffu, 0x40500000u, 0x7e0202ffu, 0x3f800000u});
    if (clamp)
        code.insert(code.end(), {0xd5038002u, 256u | (257u << 9)});
    else
        code.push_back((0x10u << 25) | (2u << 17) | (1u << 9) | 256u);
    if (ngg)
        code.insert(code.end(), {0x7e100280u, 0xb07c3005u, 0xbf900009u, 0xf8000941u, 0x00000008u});
    code.insert(code.end(), {pixel ? 0xf800180fu : 0xf80008cfu, 0x02020202u, 0xbf810000u});
    return code;
}
Words vertex(bool clamp, GraphicsFloatMode mode) {
    const auto code = program(clamp, false);
    return recompile_vertex(code.data(), code.size(), nullptr, nullptr, false, 0, {}, {}, mode);
}
Words pixel(bool clamp, bool ieee, bool dx10, bool known = true) {
    const auto code = program(clamp, true);
    FragmentFloatFlags flags;
    flags.available = known;
    flags.ieee_mode = ieee;
    flags.dx10_clamp = dx10;
    return recompile_fragment(code.data(), code.size(), nullptr, nullptr, UINT32_MAX, nullptr,
                              false, {RecompileDiagnosticStage::Fragment, 0}, {true, 0xc0}, {},
                              flags);
}
Words ngg(bool clamp, GraphicsFloatMode mode) {
    const auto code = program(clamp, false, true);
    NggSubgroupShellConfig config;
    config.float_mode = mode;
    return recompile_ngg_subgroup(code.data(), code.size(), nullptr, config);
}
}   // namespace

TEST(LaunchFloatSpecials, NativeVertexAndNggUseTheirProducingLaunch) {
    for (const auto compile : {vertex, ngg}) {
        const auto clamp = compile(true, kUsual), max = compile(false, kUsual);
        ASSERT_FALSE(clamp.empty());
        ASSERT_FALSE(max.empty());
        EXPECT_NE(compile(true, kNanPasses), clamp);
        EXPECT_EQ(compile(false, kNanPasses), max);
        EXPECT_NE(compile(false, kIeee), max);
        EXPECT_EQ(compile(true, kIeee), clamp);
    }
}

TEST(LaunchFloatSpecials, APixelShaderUsesItsOwnLaunchAndTheUsualOneWhenUnknown) {
    const auto clamp = pixel(true, false, true), max = pixel(false, false, true);
    ASSERT_FALSE(clamp.empty());
    ASSERT_FALSE(max.empty());
    EXPECT_NE(pixel(true, false, false), clamp);
    EXPECT_EQ(pixel(false, false, false), max);
    EXPECT_NE(pixel(false, true, true), max);
    EXPECT_EQ(pixel(true, true, true), clamp);
    // No recorded launch: a clamp still turns a NaN into zero.
    EXPECT_EQ(pixel(true, false, false, false), clamp);
    EXPECT_EQ(pixel(false, false, false, false), max);
}

TEST(LaunchFloatSpecials, TheShaderKeySeparatesTheClampModes) {
    ShaderCompileKey key;
    key.stage = ShaderProgramStage::Vertex;
    key.code = std::make_shared<const Words>(program(true, false));
    key.code_hash = hash_shader_code(*key.code);
    key.vertex_float_mode = kUsual;
    auto passes = key;
    passes.vertex_float_mode = kNanPasses;
    EXPECT_FALSE(key == passes);
    EXPECT_NE(ShaderCompileKeyHash::compute_impl<true>(key),
              ShaderCompileKeyHash::compute_impl<true>(passes));
    EXPECT_NE(ShaderCompileKeyHash::compute_impl<false>(key),
              ShaderCompileKeyHash::compute_impl<false>(passes));
}

TEST(LaunchFloatSpecials, ACaptureKeepsTheClampModeAndGrowsOnlyForIt) {
    GpuCaptureFile file;
    file.draws.resize(2);
    for (auto& draw : file.draws) draw.vertex_float_mode = kUsual;
    std::vector<uint8_t> plain, bytes;
    std::string error;
    ASSERT_TRUE(serialize_gpu_capture(file, plain, error)) << error;
    file.draws[1].vertex_float_mode = kNanPasses;
    ASSERT_TRUE(serialize_gpu_capture(file, bytes, error)) << error;
    GpuCaptureFile loaded;
    ASSERT_TRUE(deserialize_gpu_capture(plain, loaded, error)) << error;
    EXPECT_LT(loaded.format_version, 82u);
    ASSERT_TRUE(deserialize_gpu_capture(bytes, loaded, error)) << error;
    EXPECT_EQ(loaded.format_version, 82u);
    ASSERT_EQ(loaded.draws.size(), 2u);
    EXPECT_EQ(loaded.draws[0].vertex_float_mode, kUsual);
    EXPECT_EQ(loaded.draws[1].vertex_float_mode, kNanPasses);
    // The tail is: two draws, their bytes, no failed draws.
    for (size_t cut = 1; cut <= 10; ++cut) {
        const std::vector<uint8_t> bad(bytes.begin(), bytes.end() - cut);
        EXPECT_FALSE(deserialize_gpu_capture(bad, loaded, error)) << cut;
    }
    auto bad = bytes;
    bad.at(bad.size() - 5) = 2;
    EXPECT_FALSE(deserialize_gpu_capture(bad, loaded, error));
}

TEST(LaunchFloatSpecials, ARefusedShaderRecordKeepsTheClampMode) {
    for (const bool shell : {false, true})
        for (const auto mode : {kUsual, kNanPasses}) {
            RefusedGraphicsInputs g;
            g.selector =
                shell ? RefusedGraphicsCompiler::NggSubgroup : RefusedGraphicsCompiler::Vertex;
            g.raw = program(true, false);
            g.invocation.code = g.raw;
            g.invocation.expected_reject = "synthetic terminal";
            (shell ? g.shell.float_mode : g.vertex_float_mode) = mode;
            const auto path = prosper_test::test_scratch_dir() / "launch-float-specials.inputs";
            ASSERT_TRUE(write_refused_graphics_inputs(path, "vs", g));
            std::ifstream file(path, std::ios::binary);
            const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(file), {}};
            EXPECT_EQ(bytes.at(8), mode.clamp_passes_nan ? 10 : 5);
            const auto decoded = decode_refused_shader_inputs(bytes);
            ASSERT_TRUE(decoded.graphics);
            EXPECT_EQ(shell ? decoded.graphics->shell.float_mode
                            : decoded.graphics->vertex_float_mode,
                      mode);
            EXPECT_EQ(refused_graphics_inputs_identity(*decoded.graphics),
                      refused_graphics_inputs_identity(g));
            auto other = g;
            (shell ? other.shell.float_mode : other.vertex_float_mode) =
                mode == kUsual ? kNanPasses : kUsual;
            EXPECT_NE(refused_graphics_inputs_identity(other), refused_graphics_inputs_identity(g));
        }
}
