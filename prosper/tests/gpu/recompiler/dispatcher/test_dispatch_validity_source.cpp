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

TEST(DispatchValiditySource, TheAnalysisAnswersUnlessAScopeSaysOtherwise) {
    ASSERT_EQ(ValiditySourceScope::active(), nullptr);
    const auto code = fixture::value_through_vcc();
    const auto resources = prosper::test::arbitrary_placeholder::table();
    constexpr uint64_t address = 0x7d29000000ull;
    const auto module = recompile_compute(code.data(), code.size(), &resources,
                                          prosper::test::arbitrary_placeholder::config(),
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_EQ(arbitrary_placeholder_reads(module).total(), 0u);
    EXPECT_EQ(module, compile(code, ValiditySource::Analysis).module);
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

// The first address leaves its registers without a dword, although the guest defined them. Forming the
// second one adds to the program's own address, which reads neither.
TEST(DispatchValiditySource, ATableAddressMayBeFormedAgain) {
    const auto got = compile(fixture::table_address_formed_twice(), ValiditySource::Analysis);
    EXPECT_FALSE(got.module.empty()) << got.rejection;
    EXPECT_GE(got.regions, 1u);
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

// Where no lane may be on, the result of a first-lane read is some lane's word only while one is. A
// compare in the same lanes may have it, in this case and in the next; one in more lanes may not.
TEST(DispatchValiditySource, AFirstLaneIsReadInTheLanesItCameFrom) {
    constexpr uint32_t kCmpxEqS12V9 = 0x7da4120cu;   // v_cmpx_eq_u32 s12, v9
    const auto program = [](bool restored, bool next_case) {
        return Words{s_mov64(24, kExec),
                     0xd4c1006au,
                     0x100u | (0xa0u << 9u),   // vcc = v0 < 32
                     s_and_saveexec(26, kVcc),
                     v_mov(9, kSeven),
                     v_readfirstlane(12, 9),
                     next_case ? kVcczSkipsOne : 0xbf800000u,
                     v_mov(7, kOne),
                     restored ? s_mov64(kExec, 24) : 0xbf800000u,
                     kCmpxEqS12V9,
                     s_mov64(kExec, 24),
                     kNextBlock,
                     kEnd};
    };
    for (const bool next_case : {false, true}) {
        SCOPED_TRACE(next_case);
        const auto same = compile_region(program(false, next_case), 64, ValiditySource::Analysis);
        EXPECT_FALSE(same.module.empty()) << same.rejection;
        const auto more = compile_region(program(true, next_case), 64, ValiditySource::Analysis);
        EXPECT_TRUE(more.module.empty());
    }
}

// EXEC enables every lane, so the guest never takes the branch past the write of s30. The
// dispatcher joins both paths, drops the word, and would read zero for it.
TEST(DispatchValiditySource, ADefinedWordNoVariableHoldsIsRefused) {
    const Words code{0xd4c20014u,  0x00010100u,   // v_cmp_eq_u32 s[20:21], v0, 0
                     0xbf880002u,   // s_cbranch_execz +2
                     0xbe940380u,   // s_mov_b32 s20, 0
                     0xbe9e03c1u,   // s_mov_b32 s30, -1
                     v_mov(6, 30), kNextBlock,  v_mov(7, v(6)), kEnd};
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
                     0x00010b14u, v_mov(6, 24),     v_cmp(kOne, 6), kNextBlock, kEnd};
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
            // v6 is where s24 went.
            EXPECT_NE(refused.rejection.find("word=v6"), std::string::npos) << refused.rejection;
        }
    }
}

// One arm spills a dword into the lane and the other half of a mask. The dispatcher keeps those in
// two variables, and only in Wave64 compute does something say which of them the reload has to take.
TEST(DispatchValiditySource, ASlotWithADwordOnOneArmAndAMaskOnTheOtherIsNotRead) {
    const auto program = [](uint32_t other_arm) {
        return Words{v_mov(0, kOne), v_mov(1, kSeven),
                     0xbe960387u,   // s_mov_b32 s22, 7
                     0x7d840080u,   // v_cmp_eq_u32 vcc, 0, v0
                     0xbf860003u,   // s_cbranch_vccz to the other arm
                     0xd7610014u, 0x00010a16u,   // v_writelane_b32 v20, s22, 5
                     0xbf820002u,   // s_branch over it
                     0xd7610014u, other_arm, 0xd7600018u,
                     0x00010b14u,   // v_readlane_b32 s24, v20, 5
                     v_mov(6, 24), v_cmp(kOne, 6),
                     // Three blocks no structured form takes.
                     0x7c020100u, kVcczSkipsOne, v_mov(2, kOne), 0x7d840100u, 0xbf870001u,
                     0xbf82fffdu, 0xf800180fu, 0x06060606u,   // exp mrt0 v6, v6, v6, v6 done vm
                     kEnd};
    };
    constexpr uint32_t kSpillS22 = 0x00010a16u, kSpillVccLo = 0x00010a6au;
    const auto dwords = compile_sampling(program(kSpillS22), ValiditySource::Analysis);
    EXPECT_FALSE(dwords.module.empty()) << dwords.rejection;
    EXPECT_GE(dwords.regions, 1u);
    const auto mixed = compile_sampling(program(kSpillVccLo), ValiditySource::Analysis);
    EXPECT_TRUE(mixed.module.empty());
    EXPECT_NE(mixed.rejection.find("pc=10 reason=defined-word-not-kept"), std::string::npos)
        << mixed.rejection;
    // The same in Wave32 compute, where a lane mask is one word and has no tag either.
    const auto wave32 = [&](uint32_t other_arm) {
        auto code = program(other_arm);
        code.erase(code.end() - 3, code.end() - 1);   // the export
        return compile_region(code, 32, ValiditySource::Analysis);
    };
    const auto control = wave32(kSpillS22);
    EXPECT_FALSE(control.module.empty()) << control.rejection;
    EXPECT_TRUE(wave32(kSpillVccLo).module.empty());
}

// The guest writes SCC before a barrier and branches on it behind one. A phase hands SCC on as a
// value without a mark, and it is genuine only where the phase before proved it.
TEST(DispatchValiditySource, AnSccWrittenBeforeABarrierDecidesABranchBehindIt) {
    const auto program = [](uint32_t define_scc) {
        Words code{v_mov(1, 150), v_readfirstlane(12, 0),
                   // Three blocks no structured form takes.
                   0x7c020100u, kVcczSkipsOne, v_mov(2, kOne), 0x7d840100u, 0xbf870001u,
                   0xbf82fffdu, define_scc,
                   0xbf8a0000u,   // s_barrier
                   0xbf840001u,   // s_cbranch_scc0 +1
                   v_mov(1, kSeven)};
        fixture::append_dispatched_output(code);
        return code;
    };
    constexpr uint32_t kSccFromS12 = 0xbf06800cu, kNothing = 0xbf800000u;
    const auto defined = compile(program(kSccFromS12), ValiditySource::Analysis);
    EXPECT_FALSE(defined.module.empty()) << defined.rejection;
    const auto never = compile(program(kNothing), ValiditySource::Analysis);
    EXPECT_TRUE(never.module.empty());
    EXPECT_NE(never.rejection.find("poisoned-scc"), std::string::npos) << never.rejection;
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
