// #5518: whether a draw has one sample per pixel is a compile input. It must reach the recompiler,
// its cache and every recording, and an older recording must not acquire it from a default.
#include "build_revision.hpp"
#include "fixtures/ps_pull_model_fixture.hpp"
#include "gpu/capture/fragment_compile_case.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {
constexpr uint32_t kAncillary = 1u << 13;

FragmentCompileCase compile_case(bool single_sample) {
    FragmentCompileCase c;
    c.compiler = std::string(prosper::embedded_build_revision()) + ':' +
                 prosper::embedded_build_source_identity();
    c.program_address = 0x10005518;
    // v6 = v_bfe_u32(v0, 8, 4); compare the never-loaded v3; export.
    c.code = {0xd5480006u, 0x02111100u, 0x7d040680u, 0x7e120280u, 0x021012f2u,
              0x7e140280u, 0x7e1602f2u, 0xf800180fu, 0x0b0a0908u, 0xbf810000u};
    c.has_system_inputs = true;
    c.system_inputs = {kAncillary, kAncillary};
    c.system_inputs.retain_sample_count(single_sample, 0);
    c.wave32 = true;
    c.interpolation = fragment_interpolation_layout(c.code.data(), c.code.size(), &c.system_inputs);
    std::vector<uint32_t> source;
    {
        const CompilerChoiceScope choices(c.choices);
        TerminalRejectCapture rejection;
        source = recompile_fragment(c.code.data(), c.code.size(), nullptr, &c.system_inputs,
                                    UINT32_MAX, &c.interpolation, c.wave32,
                                    {RecompileDiagnosticStage::Fragment, c.program_address});
        const auto rejects = rejection.take();
        if (!rejects.empty())
            c.expected_reject = rejects.back().first + " " + rejects.back().second;
    }
    finish_fragment_compile_case(c, std::move(source));
    return c;
}
}   // namespace

TEST(SampleCountCompileInputs, OnlyAnObservedSingleSampleDrawThatLoadsAncillaryIsProved) {
    PixelSystemInputMapping input{kAncillary, kAncillary};
    input.retain_sample_count(true, 0);
    EXPECT_TRUE(input.single_sample);
    input.retain_sample_count(true, 8u);   // another field of the register
    EXPECT_TRUE(input.single_sample);
    for (uint32_t log2_samples = 1; log2_samples <= 4; ++log2_samples) {
        input.retain_sample_count(true, log2_samples);
        EXPECT_FALSE(input.single_sample) << log2_samples;
    }
    input.retain_sample_count(false, 0);
    EXPECT_FALSE(input.single_sample);
    for (auto unused :
         {PixelSystemInputMapping{0, kAncillary}, PixelSystemInputMapping{0x100u, 0x100u}}) {
        unused.retain_sample_count(true, 0);
        EXPECT_FALSE(unused.single_sample);
        unused.single_sample = true;
        EXPECT_FALSE(unused.canonical());
    }
}

TEST(SampleCountCompileInputs, ARecordedCaseReplaysItsOwnSampleCount) {
    const auto proved = compile_case(true);
    ASSERT_TRUE(proved.complete) << proved.reason;
    ASSERT_TRUE(proved.expected_produced) << proved.expected_reject;
    const auto bytes = encode_fragment_compile_case(proved);
    ASSERT_GT(bytes.size(), 9u);
    EXPECT_EQ(bytes[8], 10);
    const auto loaded = decode_fragment_compile_case(bytes);
    EXPECT_EQ(loaded.system_inputs, proved.system_inputs);
    EXPECT_EQ(replay_fragment_compile_case(loaded, true), proved.source);

    // Unproved cases keep the schema they had, so existing recordings stay byte-identical.
    const auto unproved = compile_case(false);
    ASSERT_TRUE(unproved.complete) << unproved.reason;
    EXPECT_TRUE(unproved.expected_produced) << "only sample 0 is drawn either way";
    const auto older = encode_fragment_compile_case(unproved);
    EXPECT_LT(older[8], 10);
    EXPECT_FALSE(decode_fragment_compile_case(older).system_inputs.single_sample);
}

TEST(SampleCountCompileInputs, ACaseCannotClaimSamplesWithoutSystemInputs) {
    auto c = compile_case(true);
    c.has_system_inputs = false;
    EXPECT_THROW(encode_fragment_compile_case(c), std::runtime_error);
    c.has_system_inputs = true;
    c.system_inputs.ena = 0;
    EXPECT_THROW(encode_fragment_compile_case(c), std::runtime_error);
}
}   // namespace prosper::gpu
