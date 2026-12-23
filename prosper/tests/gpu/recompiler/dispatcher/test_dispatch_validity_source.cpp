// test_dispatch_validity_source -- the two implementations of DispatchValidity, chosen by
// ValiditySourceScope: the plan's relay marks and the validity analysis (plan step 9).
#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/dispatch_validity.hpp"
#include "gpu/recompiler/dispatcher/dispatcher_matrix.hpp"
#include "gpu/recompiler/dispatcher/validity_source.hpp"
#include "gpu/recompiler/ir/word_facts_fixture.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {
namespace fixture = prosper::test::dispatch_validity;
namespace matrix = prosper::test::dispatcher;
using namespace prosper::gpu;
using namespace prosper::gpu::dispatcher;
using namespace prosper::test::word_facts;
using matrix::Words;

constexpr uint32_t kNextBlock = 0xbf820000u, kVcczSkipsOne = 0xbf860001u, kEnd = 0xbf810000u;
constexpr uint32_t kOne = 129, kSeven = 135;   // inline constants

struct Verdict {
    Words module;
    std::string rejection;
    size_t regions = 0, fallbacks = 0, missing_reads = 0;
    uint64_t arbitrary_reads = 0;   // reads that take a register for never loaded
};

Verdict compile(const Words& code, ValiditySource source) {
    static uint64_t address = 0x7d2a000000ull;
    const auto resources = prosper::test::arbitrary_placeholder::table();
    ValiditySourceScope scope(source);
    const MissingRegisterReadCapture reads;
    Verdict out;
    out.module = recompile_compute(code.data(), code.size(), &resources,
                                   prosper::test::arbitrary_placeholder::config(),
                                   {RecompileDiagnosticStage::Compute, ++address});
    if (out.module.empty()) out.rejection = last_terminal_reject_reason(address);
    out.regions = scope.regions;
    out.fallbacks = scope.fallbacks;
    out.missing_reads = reads.reads().size();
    out.arbitrary_reads = arbitrary_placeholder_reads(out.module).total();
    return out;
}

Verdict compile_sampling(const Words& code, ValiditySource source) {
    static uint64_t address = 0x7d2b000000ull;
    const auto resources = fixture::sampled_table();
    ValiditySourceScope scope(source);
    Verdict out;
    out.module =
        recompile_fragment(code.data(), code.size(), &resources, nullptr, UINT32_MAX, nullptr,
                           false, {RecompileDiagnosticStage::Fragment, ++address});
    if (out.module.empty()) out.rejection = last_terminal_reject_reason(address);
    out.regions = scope.regions;
    out.fallbacks = scope.fallbacks;
    return out;
}

matrix::Compiled compile_region(const Words& code, uint32_t wave, ValiditySource source) {
    ValiditySourceScope scope(source);
    return matrix::compile_compute(code, {wave, wave, wave});
}
}   // namespace

TEST(DispatchValiditySource, ThePlanAnswersUnlessAScopeSaysOtherwise) {
    ASSERT_EQ(ValiditySourceScope::active(), nullptr);
    const auto code = fixture::value_through_vcc();
    const auto resources = prosper::test::arbitrary_placeholder::table();
    constexpr uint64_t address = 0x7d29000000ull;
    const auto module = recompile_compute(code.data(), code.size(), &resources,
                                          prosper::test::arbitrary_placeholder::config(),
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_EQ(arbitrary_placeholder_reads(module).total(), 1u);
    EXPECT_EQ(module, compile(code, ValiditySource::Plan).module);
}

TEST(DispatchValiditySource, TheAnalysisFollowsAValueThroughVccAndAFirstLane) {
    const auto code = fixture::value_through_vcc();
    const Verdict plan = compile(code, ValiditySource::Plan);
    EXPECT_FALSE(plan.module.empty()) << plan.rejection;
    EXPECT_EQ(plan.arbitrary_reads, 1u);   // it lost sight of the value and takes it for unloaded
    const Verdict analysis = compile(code, ValiditySource::Analysis);
    EXPECT_FALSE(analysis.module.empty()) << analysis.rejection;
    EXPECT_GE(analysis.regions, 1u);
    EXPECT_EQ(analysis.fallbacks, 0u);
    EXPECT_EQ(analysis.missing_reads, 0u);
    EXPECT_EQ(analysis.arbitrary_reads, 0u);
}

// The program never writes the sampler's words and the launch does not say how many user SGPRs
// there are, so the plan does not know them and drops the texel. The emitter takes the sampler from
// the resource table, so the texel is loaded data all the same.
TEST(DispatchValiditySource, OnlyTheAnalysisKnowsATexelWhoseSamplerIsNeverWritten) {
    const auto code = fixture::texel_read_under_a_narrower_exec();
    const auto plan = compile_sampling(code, ValiditySource::Plan);
    EXPECT_TRUE(plan.module.empty());
    EXPECT_NE(plan.rejection.find("fabricated-fresh-mask-source"), std::string::npos)
        << plan.rejection;
    const auto analysis = compile_sampling(code, ValiditySource::Analysis);
    EXPECT_FALSE(analysis.module.empty()) << analysis.rejection;
    EXPECT_EQ(analysis.fallbacks, 0u);
}

// s17 = s60, which nothing wrote: the guest samples with a word that has no value, on every path or
// on one of two.
TEST(DispatchValiditySource, ASamplerWordWrittenWithoutAValueRefusesTheSample) {
    constexpr uint32_t kMissing = 0xbe91033cu, kSccTrue = 0xbf068080u, kScc1SkipsOne = 0xbf850001u;
    for (const Words& before : {Words{kMissing}, Words{kSccTrue, kScc1SkipsOne, kMissing}}) {
        const auto code = fixture::texel_read_under_a_narrower_exec(before);
        const auto refused = compile_sampling(code, ValiditySource::Analysis);
        EXPECT_TRUE(refused.module.empty());
        EXPECT_NE(refused.rejection.find("missing-sampler-word"), std::string::npos)
            << refused.rejection;
    }
    // s17 = 0 is a value.
    const auto written = compile_sampling(fixture::texel_read_under_a_narrower_exec({0xbe910380u}),
                                          ValiditySource::Analysis);
    EXPECT_FALSE(written.module.empty()) << written.rejection;
}

// Lane 0..31 write v9 and s12 takes the first of them; then every lane reads s12. Without the
// branch EXEC may be empty: v_readfirstlane reads lane 0 of v9, which never had a value. The inner
// branch makes the reader a case of its own: inside one case the emitter's own marks answer.
// The plan accepts the unguarded program too, which is a defect of the plan's rules: they take s12
// for good when v9 is good in EXEC's lanes, and forget that EXEC may have none.
TEST(DispatchValiditySource, AFirstLaneNeedsABranchThatProvesALaneOn) {
    const auto program = [](bool guarded) {
        return Words{s_mov64(24, kExec),
                     0xd4c1006au,
                     0x100u | (0xa0u << 9u),   // vcc = v0 < 32
                     s_and_saveexec(26, kVcc),
                     guarded ? 0xbf880006u : kNextBlock,   // s_cbranch_execz to the last s_mov
                     v_mov(9, kSeven),
                     v_readfirstlane(12, 9),
                     kVcczSkipsOne,
                     v_mov(7, kOne),
                     s_mov64(kExec, 24),
                     v_cmp(12, 6),
                     s_mov64(kExec, 24),
                     kEnd};
    };
    const auto proved = compile_region(program(true), 64, ValiditySource::Analysis);
    EXPECT_FALSE(proved.module.empty()) << proved.rejection;
    const auto open = compile_region(program(false), 64, ValiditySource::Analysis);
    EXPECT_TRUE(open.module.empty());
    EXPECT_NE(open.rejection.find("s12"), std::string::npos) << open.rejection;
}

// The guest defined s22, but the dispatcher holds s[20:21] as one Bool per lane and so has no
// variable for a dword counted from it.
TEST(DispatchValiditySource, ADefinedWordNoVariableHoldsIsRefused) {
    const Words code{0xd4c20014u,        0x00010100u,   // v_cmp_eq_u32 s[20:21], v0, 0
                     sop1(0x16, 22, 20),   // s_ff1_i32_b64 s22, s[20:21]
                     kNextBlock,         v_mov(6, 22), kNextBlock, v_mov(7, v(6)), kEnd};
    const auto out = compile_region(code, 64, ValiditySource::Analysis);
    EXPECT_TRUE(out.module.empty());
    EXPECT_NE(out.rejection.find("reason=defined-word-not-kept"), std::string::npos)
        << out.rejection;
}

// s22 goes to lane 5 of v20 in one block and comes back in another. Where the first block can be
// skipped, or s22 = s60, which nothing wrote, the slot has no value to give.
TEST(DispatchValiditySource, ASpilledScalarIsGenuineWhereEveryPathSpilledIt) {
    const auto program = [](uint32_t define_s22, uint32_t before_the_spill) {
        return Words{define_s22,  before_the_spill,
                     0xd7610014u,   // v_writelane_b32 v20, s22, 5
                     0x00010a16u, kNextBlock,
                     0xd7600018u,   // v_readlane_b32 s24, v20, 5
                     0x00010b14u, v_mov(6, 24),     v_cmp(12, 6), kNextBlock, kEnd};
    };
    constexpr uint32_t kDefined = 0xbe960387u, kMissing = 0xbe96033cu;   // s22 = 7, s22 = s60
    constexpr uint32_t kNothing = 0xbf800000u, kVcczSkipsTwo = 0xbf860002u;
    for (const auto source : {ValiditySource::Plan, ValiditySource::Analysis}) {
        SCOPED_TRACE(static_cast<int>(source));
        const auto spilled = compile_region(program(kDefined, kNothing), 64, source);
        EXPECT_FALSE(spilled.module.empty()) << spilled.rejection;
        for (const Words& code : {program(kDefined, kVcczSkipsTwo), program(kMissing, kNothing)}) {
            const auto refused = compile_region(code, 64, source);
            EXPECT_TRUE(refused.module.empty());
            EXPECT_NE(refused.rejection.find("s24"), std::string::npos) << refused.rejection;
        }
    }
}

// v9 is marked and has no value, so the dispatcher keeps no variable for it. The code after the
// region may still read it, and must find the mark.
TEST(DispatchValiditySource, AMarkOfARegisterTheRegionDoesNotNameSurvives) {
    const Words code{v_mov(6, kOne), kNextBlock, v_mov(7, v(6)), kEnd};
    for (const auto source : {ValiditySource::Plan, ValiditySource::Analysis}) {
        SCOPED_TRACE(static_cast<int>(source));
        ValiditySourceScope scope(source);
        ScalarSourceMarks unloaded;
        unloaded.placeholder = unloaded.hard = unloaded.arbitrary = true;
        RegState after;
        const auto out = matrix::compile_compute(
            code, {64, 64, 64},
            [&](SpirvCompute&, RegState& state) { state.vreg_source_marks[9] = unloaded; },
            [&](const RegState& state) { after = state; });
        ASSERT_FALSE(out.module.empty()) << out.rejection;
        ASSERT_TRUE(after.vreg_source_marks.contains(9));
        EXPECT_TRUE(after.vreg_source_marks.at(9).placeholder);
        EXPECT_TRUE(after.vreg_source_marks.at(9).arbitrary);
        EXPECT_FALSE(after.vreg_source_marks.contains(8) &&
                     after.vreg_source_marks.at(8).placeholder);
    }
}

// Every dispatcher route of the matrix: what the plan accepts, the analysis accepts, as the same
// module.
TEST(DispatchValiditySource, TheMatrixCompilesToTheSameModules) {
    size_t same = 0, both_refuse = 0, differ = 0;
    for (const auto& body : matrix::bodies())
        for (uint32_t f = 0; f < static_cast<uint32_t>(matrix::Frame::Count); ++f)
            for (const auto& v : matrix::compute_variants()) {
                const auto frame = static_cast<matrix::Frame>(f);
                const Words code = matrix::program(body, frame, v.wave);
                const auto under = [&](ValiditySource source) {
                    ValiditySourceScope scope(source);
                    return matrix::compile_compute(code, v);
                };
                const auto plan = under(ValiditySource::Plan);
                const auto analysis = under(ValiditySource::Analysis);
                const std::string name =
                    std::string(body.name) + '/' + matrix::frame_name(frame) + '/' + v.name();
                EXPECT_EQ(analysis.module.empty(), plan.module.empty())
                    << name << " plan: " << plan.rejection << " analysis: " << analysis.rejection;
                if (plan.module.empty())
                    ++both_refuse;
                else if (plan.module == analysis.module)
                    ++same;
                else
                    ++differ;
            }
    std::printf("dispatch-validity same=%zu differ=%zu refused=%zu\n", same, differ, both_refuse);
    EXPECT_GT(same, 1000u);
    EXPECT_EQ(differ, 0u);
}
