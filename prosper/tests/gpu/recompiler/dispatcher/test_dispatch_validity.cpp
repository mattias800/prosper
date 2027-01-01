// test_dispatch_validity -- whole programs through the dispatcher, whose registers are genuine or not
// by the validity analysis (dispatcher/guest_validity.hpp).
#include "fixtures/unloaded_only_module.hpp"
#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/dispatch_validity.hpp"
#include "fixtures/dispatcher_route.hpp"
#include "gpu/recompiler/fragment_mask_words_off.hpp"
#include "gpu/recompiler/dispatcher/dispatcher_matrix.hpp"
#include "gpu/recompiler/ir/word_facts_fixture.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

namespace {
const prosper::gpu::FragmentMaskWordsOff kOtherAttemptsOnly;
namespace fixture = prosper::test::dispatch_validity;
namespace matrix = prosper::test::dispatcher;
using namespace prosper::gpu;
using namespace prosper::test::word_facts;
using matrix::Words;

constexpr uint32_t kNextBlock = 0xbf820000u, kVcczSkipsOne = 0xbf860001u, kEnd = 0xbf810000u;
constexpr uint32_t kOne = 129, kSeven = 135;   // inline constants

struct Verdict {
    Words module;
    std::string rejection;
    bool dispatched = false;   // only of a program that compiles
    size_t missing_reads = 0;
    uint64_t arbitrary_reads = 0;   // reads that take a register for never loaded
};

Verdict compile(const Words& code, uint32_t wave = 0) {
    static uint64_t address = 0x7d2a000000ull;
    const auto resources = prosper::test::arbitrary_placeholder::table();
    const MissingRegisterReadCapture reads;
    auto config = prosper::test::arbitrary_placeholder::config();
    if (wave) {   // two waves, so that a barrier ends a phase
        config.wave_size = wave;
        config.local_x = 2 * wave;
        prosper::test::complete_compute_launch(config);
    }
    Verdict out;
    out.module = recompile_compute(code.data(), code.size(), &resources, config,
                                   {RecompileDiagnosticStage::Compute, ++address});
    if (out.module.empty()) out.rejection = last_terminal_reject_reason(address);
    out.dispatched = prosper::test::uses_dispatcher(out.module);
    out.missing_reads = reads.reads().size();
    out.arbitrary_reads = arbitrary_placeholder_reads(out.module).total();
    return out;
}

Verdict compile_sampling(const Words& code, const PixelSystemInputMapping* launch = nullptr) {
    static uint64_t address = 0x7d2b000000ull;
    const auto resources = fixture::sampled_table();
    Verdict out;
    out.module =
        recompile_fragment(code.data(), code.size(), &resources, launch, UINT32_MAX, nullptr, false,
                           {RecompileDiagnosticStage::Fragment, ++address});
    if (out.module.empty()) out.rejection = last_terminal_reject_reason(address);
    out.dispatched = prosper::test::uses_dispatcher(out.module);
    return out;
}

matrix::Compiled compile_region(const Words& code, uint32_t wave) {
    return matrix::compile_compute(code, {wave, wave, wave});
}
}   // namespace

TEST(DispatchValidity, TheAnalysisFollowsAValueThroughVccAndAFirstLane) {
    const auto code = fixture::value_through_vcc();
    const Verdict analysis = compile(code);
    EXPECT_FALSE(analysis.module.empty()) << analysis.rejection;
    EXPECT_TRUE(analysis.dispatched);
    EXPECT_EQ(analysis.missing_reads, 0u);
    EXPECT_EQ(analysis.arbitrary_reads, 0u);
}

// The program never writes the sampler's words and the launch does not say how many user SGPRs
// there are. The emitter takes the sampler from the resource table, so the texel is loaded data all the
// same.
TEST(DispatchValidity, ATexelWhoseSamplerIsNeverWrittenIsLoadedData) {
    const auto code = fixture::texel_read_under_a_narrower_exec();
    const auto analysis = compile_sampling(code);
    EXPECT_FALSE(analysis.module.empty()) << analysis.rejection;
}

// The first address leaves its registers without a dword, although the guest defined them. Forming the
// second one adds to the program's own address, which reads neither.
TEST(DispatchValidity, ATableAddressMayBeFormedAgain) {
    const auto got = compile(fixture::table_address_formed_twice());
    EXPECT_FALSE(got.module.empty()) << got.rejection;
    EXPECT_TRUE(got.dispatched);
}

// s17 = s60, which nothing wrote: the guest samples with a word that has no value, on every path or
// on one of two.
TEST(DispatchValidity, ASamplerWordWrittenWithoutAValueRefusesTheSample) {
    constexpr uint32_t kMissing = 0xbe91033cu, kSccTrue = 0xbf068080u, kScc1SkipsOne = 0xbf850001u;
    for (const Words& before : {Words{kMissing}, Words{kSccTrue, kScc1SkipsOne, kMissing}}) {
        const auto code = fixture::texel_read_under_a_narrower_exec(before);
        const auto refused = compile_sampling(code);
        EXPECT_TRUE(refused.module.empty());
        EXPECT_NE(refused.rejection.find("missing-sampler-word"), std::string::npos)
            << refused.rejection;
    }
    // s17 = 0 is a value.
    const auto written = compile_sampling(fixture::texel_read_under_a_narrower_exec({0xbe910380u}));
    EXPECT_FALSE(written.module.empty()) << written.rejection;
}

// Lane 0..31 write v9 and s12 takes the first of them; then every lane reads s12. Without the
// branch EXEC may be empty: v_readfirstlane reads lane 0 of v9, which never had a value. The inner
// branch makes the reader a case of its own: inside one case the emitter's own marks answer.
TEST(DispatchValidity, AFirstLaneNeedsABranchThatProvesALaneOn) {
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
    const auto proved = compile_region(program(true), 64);
    EXPECT_FALSE(proved.module.empty()) << proved.rejection;
    const auto open = compile_region(program(false), 64);
    EXPECT_TRUE(open.module.empty());
    EXPECT_NE(open.rejection.find("s12"), std::string::npos) << open.rejection;
}

// Where no lane may be on, the result of a first-lane read is some lane's word only while one is. A
// compare in the same lanes may have it, in this case and in the next; one in more lanes may not.
TEST(DispatchValidity, AFirstLaneIsReadInTheLanesItCameFrom) {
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
        const auto same = compile_region(program(false, next_case), 64);
        EXPECT_FALSE(same.module.empty()) << same.rejection;
        const auto more = compile_region(program(true, next_case), 64);
        EXPECT_TRUE(more.module.empty());
    }
}

// EXEC enables every lane, so the guest never takes the branch past the write of s30. The
// dispatcher joins both paths, drops the word, and would read zero for it.
TEST(DispatchValidity, ADefinedWordNoVariableHoldsIsRefused) {
    const Words code{0xd4c20014u,  0x00010100u,   // v_cmp_eq_u32 s[20:21], v0, 0
                     0xbf880002u,   // s_cbranch_execz +2
                     0xbe940380u,   // s_mov_b32 s20, 0
                     0xbe9e03c1u,   // s_mov_b32 s30, -1
                     v_mov(6, 30), kNextBlock,  v_mov(7, v(6)), kEnd};
    const auto out = compile_region(code, 64);
    EXPECT_TRUE(out.module.empty());
    EXPECT_NE(out.rejection.find("reason=defined-word-not-kept"), std::string::npos)
        << out.rejection;
}

// s22 goes to lane 5 of v20 in one block and comes back in another. Where the first block can be
// skipped, or s22 = s60, which nothing wrote, the slot has no value to give.
TEST(DispatchValidity, ASpilledScalarIsGenuineWhereEveryPathSpilledIt) {
    const auto program = [](uint32_t define_s22, uint32_t before_the_spill) {
        return Words{define_s22,  before_the_spill,
                     0xd7610014u,   // v_writelane_b32 v20, s22, 5
                     0x00010a16u, kNextBlock,
                     0xd7600018u,   // v_readlane_b32 s24, v20, 5
                     0x00010b14u, v_mov(6, 24),     v_cmp(kOne, 6), kNextBlock, kEnd};
    };
    constexpr uint32_t kDefined = 0xbe960387u, kMissing = 0xbe96033cu;   // s22 = 7, s22 = s60
    constexpr uint32_t kNothing = 0xbf800000u, kVcczSkipsTwo = 0xbf860002u;
    const auto spilled = compile_region(program(kDefined, kNothing), 64);
    EXPECT_FALSE(spilled.module.empty()) << spilled.rejection;
    for (const Words& code : {program(kDefined, kVcczSkipsTwo), program(kMissing, kNothing)}) {
        const auto refused = compile_region(code, 64);
        EXPECT_TRUE(refused.module.empty());
        // v6 is where s24 went.
        EXPECT_NE(refused.rejection.find("word=v6"), std::string::npos) << refused.rejection;
    }
}

// One arm spills a dword into the lane and the other half of a mask. The dispatcher keeps those in
// two variables, and only in Wave64 compute does something say which of them the reload has to take.
// Ninja Gaiden 4's materials read an interpolated input from v6, spill to v6 behind a test and reload
// behind another. On the way around the spill the lane has a word of another pixel, which the hardware
// picked: nothing can depend on it. A word the program moved to v6 itself is one it may know.
TEST(DispatchValidity, AWayAroundTheSpillMayFindAnInterpolatedInput) {
    const auto program = [](Words before) {
        before.insert(before.end(), {
                                        0xbe840387u,   // s_mov_b32 s4, 7
                                        0xbf068004u,
                                        0xbf840003u,   // s_cmp_eq_u32 s4, 0; around
                                        0xd7610006u,
                                        0x00011804u,   // v_writelane_b32 v6, s4, 12
                                        0xbf820001u,   // s_branch
                                        0xbf85fffbu,   // back into the spill: no structured region
                                        0xbf068104u,
                                        0xbf840003u,   // s_cmp_eq_u32 s4, 1; around
                                        0xd760000cu,
                                        0x00011906u,   // v_readlane_b32 s12, v6, 12
                                        0x7e00020cu,   // v_mov_b32 v0, s12
                                        0xf800180fu,
                                        0x00000000u,
                                        kEnd,
                                    });
        const PixelSystemInputMapping launch{2, 2};   // I and J of the pixel centre, in v0 and v1
        return compile_sampling(before, &launch);
    };
    const Verdict interpolated = program({0xc8180c02u});   // v_interp_mov_f32 v6, p0, attr3.x
    EXPECT_FALSE(interpolated.module.empty()) << interpolated.rejection;
    EXPECT_TRUE(interpolated.dispatched);
    const Verdict moved = program({0xc8180c02u, 0x7e0c0287u});
    EXPECT_TRUE(moved.module.empty()) << "v_mov_b32 v6, 7";
}

TEST(DispatchValidity, ASlotWithADwordOnOneArmAndAMaskOnTheOtherIsNotRead) {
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
    const auto dwords = compile_sampling(program(kSpillS22));
    EXPECT_FALSE(dwords.module.empty()) << dwords.rejection;
    EXPECT_TRUE(dwords.dispatched);
    const auto mixed = compile_sampling(program(kSpillVccLo));
    EXPECT_TRUE(mixed.module.empty());
    EXPECT_NE(mixed.rejection.find("pc=10 reason=defined-word-not-kept"), std::string::npos)
        << mixed.rejection;
    // The same in Wave32 compute, where a lane mask is one word and has no tag either.
    const auto wave32 = [&](uint32_t other_arm) {
        auto code = program(other_arm);
        code.erase(code.end() - 3, code.end() - 1);   // the export
        return compile_region(code, 32);
    };
    const auto control = wave32(kSpillS22);
    EXPECT_FALSE(control.module.empty()) << control.rejection;
    EXPECT_TRUE(wave32(kSpillVccLo).module.empty());
}

// Onimusha's pixel program 0x219d65ce00 spills half of an image descriptor that s_bfm_b64 made. In
// Wave32 a lane mask is one word, so the pair is a number and comes back as one.
TEST(DispatchValidity, AWave32BitfieldPairIsSpilledAsANumber) {
    const auto program = [](uint32_t before_the_spill) {
        return Words{0xbe960387u,   // s_mov_b32 s22, 7
                     0x929aac8cu,   // s_bfm_b64 s[26:27], 12, 44
                     0x7d840080u,   // v_cmp_eq_u32 vcc, 0, v0
                     0xbf860003u,   // s_cbranch_vccz to the other arm
                     0xd7610014u,      0x00010a16u,   // v_writelane_b32 v20, s22, 5
                     0xbf820003u,   // s_branch over it
                     before_the_spill, 0xd7610014u,    0x00010a1au,   // v_writelane_b32 v20, s26, 5
                     0xd7600018u,      0x00010b14u,   // v_readlane_b32 s24, v20, 5
                     v_mov(6, 24),     v_cmp(kOne, 6), kNextBlock,  kEnd};
    };
    constexpr uint32_t kNothing = 0xbf800000u, kMaskInS26 = 0xbe9a037eu;   // s_mov_b32 s26, exec_lo
    const auto number = compile_region(program(kNothing), 32);
    EXPECT_FALSE(number.module.empty()) << number.rejection;
    EXPECT_TRUE(compile_region(program(kMaskInS26), 32).module.empty());
}

// The lowering side of the same rule: the dwords alone, or V_WRITELANE stores the mask.
TEST(DispatchValidity, AWave32BitfieldPairHasNoMask) {
    for (const uint32_t wave : {32u, 64u}) {
        SCOPED_TRACE(wave);
        bool seen = false;
        const auto out = matrix::compile_compute(
            {0x929aac8cu, kEnd}, {.wave = wave, .lanes = wave, .body = true}, {},   // s[26:27]
            [&](const RegState& state) {
                seen = true;
                EXPECT_TRUE(state.sreg.contains(26) && state.sreg.contains(27));
                EXPECT_EQ(state.sreg_bool.contains(26), wave == 64);
            });
        EXPECT_TRUE(seen) << out.rejection;
    }
}

// The guest writes SCC before a barrier and branches on it behind one. A phase hands SCC on as a
// value without a mark, and it is genuine only where the phase before proved it.
TEST(DispatchValidity, AnSccWrittenBeforeABarrierDecidesABranchBehindIt) {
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
    const auto defined = compile(program(kSccFromS12));
    EXPECT_FALSE(defined.module.empty()) << defined.rejection;
    const auto never = compile(program(kNothing));
    // No instruction fixed that SCC, so either value is one the guest could have had (ADR 0038).
    EXPECT_TRUE(prosper::test::refused_or_unloaded_only(never.module));
}

// The same for a lane mask in VCC: behind the barrier it is the EXEC under which v20 is loaded and
// then compared.
TEST(DispatchValidity, AVccWrittenBeforeABarrierIsAMaskBehindIt) {
    constexpr uint32_t kCmpV1 = 0x7d880300u, kCmpUnloaded = 0x7d883d00u;   // vcc = v0 > v1, v30
    for (const uint32_t wave : {32u, 64u}) {
        SCOPED_TRACE(wave);
        const auto program = [&](uint32_t define_vcc) {
            Words code{v_mov(1, 150),
                       // Three blocks no structured form takes.
                       0x7c020100u, kVcczSkipsOne, v_mov(2, kOne), 0x7d840100u, 0xbf870001u,
                       0xbf82fffdu, define_vcc,
                       0xbf8a0000u,   // s_barrier
                       wave == 64 ? 0xbefe046au : 0xbefe036au,   // s_mov exec, vcc
                       v_mov(20, kSeven), kNextBlock,
                       0x7da42887u,   // v_cmpx_eq_u32 7, v20
                       v_mov(1, kSeven)};
            fixture::append_dispatched_output(code);
            return code;
        };
        const auto defined = compile(program(kCmpV1), wave);
        EXPECT_FALSE(defined.module.empty()) << defined.rejection;
        const auto unproved = compile(program(kCmpUnloaded), wave);
        EXPECT_TRUE(unproved.module.empty() || unproved.missing_reads) << "v30 is announced";
    }
}

// v9 is marked and has no value, so the dispatcher keeps no variable for it. The code after the
// region may still read it, and must find the mark.
TEST(DispatchValidity, AMarkOfARegisterTheRegionDoesNotNameSurvives) {
    const Words code{v_mov(6, kOne), kNextBlock, v_mov(7, v(6)), kEnd};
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
    EXPECT_FALSE(after.vreg_source_marks.contains(8) && after.vreg_source_marks.at(8).placeholder);
}
