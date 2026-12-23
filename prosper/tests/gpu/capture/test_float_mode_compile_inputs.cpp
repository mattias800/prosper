// The FLOAT_MODE declarations a device takes decide a module's text, so they are a compile input:
// each cache must key them, and a recording must replay with the producing device's answers.
#include "build_revision.hpp"
#include "fixtures/float_mode_cases.hpp"
#include "gpu/capture/fragment_compile_case.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/shader_cache_internal.hpp"
#include "gpu/recompiler/compiler_choices.hpp"
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {
class FloatModeCompileInputs : public testing::Test {
protected:
    void SetUp() override { reset(); }
    void TearDown() override { reset(); }
    static void reset() {
        reset_float_mode_support_for_test();
        clear_shader_recompile_cache();
    }
};

FragmentCompileCase compile_case(uint32_t support) {
    FragmentCompileCase c;
    c.compiler = std::string(prosper::embedded_build_revision()) + ':' +
                 prosper::embedded_build_source_identity();
    c.program_address = 0x10004059;
    // v0 = 2.0; v0 = 1.0 + v0; exp mrt0 v0.
    c.code = {0x7e0002f4u, 0x060000f2u, 0xf800180fu, 0, 0xbf810000u};
    c.float_mode = {true, 0xc0};
    c.float_mode_support = support;
    CompilerChoiceSet device;
    device.set(CompilerChoice::FloatModeSupport, support);
    std::vector<uint32_t> source;
    {
        const CompilerChoiceScope supplied(device);
        const CompilerChoiceScope choices(c.choices);
        source = recompile_fragment(c.code.data(), c.code.size(), nullptr, nullptr, UINT32_MAX,
                                    nullptr, false,
                                    {RecompileDiagnosticStage::Fragment, c.program_address},
                                    c.float_mode);
    }
    finish_fragment_compile_case(c, std::move(source));
    return c;
}
}   // namespace

TEST_F(FloatModeCompileInputs, EveryStageKeysTheDeviceAnswers) {
    for (auto stage :
         {ShaderProgramStage::Compute, ShaderProgramStage::Fragment, ShaderProgramStage::Vertex}) {
        ShaderCompileKey a;
        a.stage = stage;
        ShaderCompileKey b = a;
        b.float_mode_support = kFloatModeSupportAll;
        EXPECT_FALSE(a == b);
        EXPECT_NE(ShaderCompileKeyHash::compute(a), ShaderCompileKeyHash::compute(b));
    }
}

TEST_F(FloatModeCompileInputs, CachedComputeFollowsThePublishedDevice) {
    namespace lanes = prosper::test::ir;
    const auto& add = prosper::test::float_mode::cases()[2];
    const auto p = lanes::lane_program(
        {prosper::test::float_mode::word(add, lanes::kVdst, lanes::kVsrc0, lanes::kVsrc1)}, 64, 64);
    const auto compile = [&](uint64_t& identity) {
        return recompile_compute_shader_cached(p.code.data(), p.code.size(), &p.table, p.config,
                                               &identity);
    };
    uint64_t bare = 0, declared = 0, reused = 0;
    const auto without = compile(bare);
    ASSERT_FALSE(without.empty());
    publish_float_mode_support(kFloatModeSupportAll);
    const auto with = compile(declared);
    EXPECT_NE(with, without);
    EXPECT_NE(declared, bare);
    EXPECT_EQ(compile(reused), with);
    EXPECT_EQ(reused, declared);
    // A request that supplies the answers wins over the published ones.
    auto supplied = p.config;
    supplied.choices.set(CompilerChoice::FloatModeSupport, 0);
    EXPECT_EQ(recompile_compute_shader_cached(p.code.data(), p.code.size(), &p.table, supplied),
              without);
}

TEST_F(FloatModeCompileInputs, ARecordedCaseReplaysWithTheProducingDevice) {
    const auto c = compile_case(kFloatModeSupportAll);
    ASSERT_TRUE(c.complete) << c.reason;
    ASSERT_TRUE(c.expected_produced) << c.expected_reject;
    const auto bytes = encode_fragment_compile_case(c);
    ASSERT_GT(bytes.size(), 9u);
    EXPECT_EQ(bytes[8], 11);
    const auto loaded = decode_fragment_compile_case(bytes);
    EXPECT_EQ(loaded.float_mode_support, kFloatModeSupportAll);
    publish_float_mode_support(kFloatRte32);   // the replaying machine has another device
    EXPECT_EQ(replay_fragment_compile_case(loaded, true), c.source);

    // Without answers the case keeps its older schema, and replays without declarations.
    const auto old = compile_case(0);
    const auto older = encode_fragment_compile_case(old);
    EXPECT_LT(older[8], 11);
    EXPECT_NE(old.source, c.source);
    EXPECT_EQ(replay_fragment_compile_case(decode_fragment_compile_case(older), true), old.source);

    auto invalid = c;
    invalid.float_mode_support = kFloatModeSupportAll + 1;
    EXPECT_THROW(encode_fragment_compile_case(invalid), std::runtime_error);
}
}   // namespace prosper::gpu
