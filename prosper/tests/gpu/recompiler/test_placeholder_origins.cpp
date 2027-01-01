// Diagnostic slices distinguish missing hardware inputs from unloaded words and spills.
// Hard public compiler fixtures remain refused; unloaded-only roots now have a separate policy.
#include "fixtures/checked_compute_launch.hpp"
#include "gpu/recompiler/rdna2_cfg_scalar_sources.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_memory.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"
#include "gpu/recompiler/rdna2_placeholder_trace_memo.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
PlaceholderOriginProgram program(const std::vector<uint32_t>& words) {
    PlaceholderOriginProgram p;
    EXPECT_EQ(rdna2_walk(words.data(), words.size(), p.instructions), words.size());
    p.entry_full_exec = p.vector_profile_known = p.scalar_profile_known = true;
    p.vectors = compute_launch_vgprs(0);
    p.supplied_vectors.insert(0);
    return p;
}
std::string roots(const PlaceholderOriginProgram& p, uint32_t pc, PlaceholderWord word) {
    p.observations->changed(
        PlaceholderOriginObservations::kAnyInstruction);   // tests change the facts in place
    return format_placeholder_origins(placeholder_roots_before(p, pc, {word}));
}
} // namespace

TEST(PlaceholderOrigins, AnUnloadedWordNamesItsOriginalRegisterThroughARelay) {
    const auto p = program({0x7e0c0308u, 0x7d840d06u, 0xbf810000u});
    EXPECT_EQ(roots(p, 1, {PlaceholderFile::Vector, 6}), "origin=unloaded word=v8 at=entry");
}

TEST(PlaceholderOrigins, ALoadedButUnsuppliedWordIsALaunchInput) {
    auto p = program({0x7e0c0301u, 0x7d840d06u, 0xbf810000u});
    p.vectors = compute_launch_vgprs(1);
    EXPECT_EQ(roots(p, 1, {PlaceholderFile::Vector, 6}), "origin=launch-input word=v1 at=entry");
}

TEST(PlaceholderOrigins, APartialProfileDoesNotInventUnloadedRegisters) {
    auto p = program({0x7d840d06u, 0xbf810000u});
    p.vector_profile_known = false;
    EXPECT_EQ(roots(p, 0, {PlaceholderFile::Vector, 6}), "origin=unknown-launch word=v6 at=entry");
}

TEST(PlaceholderOrigins, TheFirstLanePicksItsWordByExec) {
    // v1 = 3 | v_cmpx_ne_u32 0, v9 | s18 = readfirstlane v1
    auto p = program({0x7e020283u, 0x7daa1280u, 0x7e240501u, 0xbf810000u});
    // Unless the analysis says so, prosper may have lost the value.
    EXPECT_EQ(roots(p, 3, {PlaceholderFile::Scalar, 18}), "origin=lost-definition word=s18 at=3");
    p.observations->arbitrary_first_lanes = {2};
    EXPECT_EQ(roots(p, 3, {PlaceholderFile::Scalar, 18}), "origin=unloaded word=s18 at=2");
    // Every lane runs: whichever it takes was written.
    const auto full = program({0x7e020283u, 0x7e240501u, 0xbf810000u});
    EXPECT_EQ(roots(full, 2, {PlaceholderFile::Scalar, 18}),
              "origin=lost-definition word=s18 at=2");
}

TEST(PlaceholderOrigins, AnUntrackedSpillSlotIsNotAnUnloadedVgpr) {
    const auto p = program({0x7d840d06u, 0xbf810000u});
    EXPECT_EQ(roots(p, 0, {PlaceholderFile::Spill, 20, 3}),
              "origin=spill word=spill-v20:3 at=entry;origin=unloaded word=v20 at=entry");
    // A lane picked at run time may be one that the program never stores.
    EXPECT_EQ(roots(p, 0, {PlaceholderFile::Spill, 20, -1}), "origin=unloaded word=v20 at=entry");
}

TEST(PlaceholderOrigins, AJoinReportsBothIncomingOrigins) {
    auto p =
        program({0xbf840002u, 0x7e0c0301u, 0xbf820001u, 0x7e0c0214u, 0x7d840d06u, 0xbf810000u});
    p.vectors = compute_launch_vgprs(1);
    const auto text = roots(p, 4, {PlaceholderFile::Vector, 6});
    EXPECT_NE(text.find("origin=launch-input word=v1 at=entry"), std::string::npos);
    EXPECT_NE(text.find("origin=unloaded word=s20 at=entry"), std::string::npos);
    EXPECT_EQ(text.find("merge"), std::string::npos);
}

TEST(PlaceholderOrigins, ALoopIsTracedThroughTheBackedgeToItsInput) {
    // s10 = s60; loop: s10 = s11; s11 = s61; conditional backedge.
    const auto p = program({0xbe8a033cu, 0xbe8a030bu, 0xbe8b033du, 0xbf85fffdu, 0xbf810000u});
    const auto text = roots(p, 3, {PlaceholderFile::Scalar, 10});
    EXPECT_NE(text.find("origin=unloaded word=s11 at=entry"), std::string::npos);
    EXPECT_NE(text.find("origin=unloaded word=s61 at=entry"), std::string::npos);
    EXPECT_EQ(text.find("loop"), std::string::npos);
}

TEST(PlaceholderOrigins, AMissingScalarLaunchInputDoesNotBecomeUnloaded) {
    auto p = program({0x7e0c0214u, 0x7d840d06u, 0xbf810000u});
    p.loaded_scalars.insert(20);
    EXPECT_EQ(roots(p, 1, {PlaceholderFile::Vector, 6}), "origin=launch-input word=s20 at=entry");
}

TEST(PlaceholderOrigins, APublishedNativeInputDoesNotChargeItsEncodedParameterField) {
    auto p = program({0xc81a0002u, 0x7d840d06u, 0xbf810000u});
    p.vectors = compute_launch_vgprs(2);
    p.native_interpolation = true;
    p.observations->native_inputs.insert(0);
    EXPECT_EQ(roots(p, 1, {PlaceholderFile::Vector, 6}), "origin=lost-definition word=v6 at=1");
}

TEST(PlaceholderOrigins, AProvedDescriptorDoesNotHideAMissingVectorAddress) {
    auto p = program({0xe0302000u, 0x80030604u, 0x7d840d06u, 0xbf810000u});
    for (int word = 12; word < 16; ++word) p.loaded_scalars.insert(word);
    p.observations->genuine_resources[0] = true;
    p.observations->arbitrary_memory_results[0] = true;
    EXPECT_EQ(roots(p, 2, {PlaceholderFile::Vector, 6}), "origin=unloaded word=v4 at=entry");
    p.observations->genuine_resources[0] = false;
    p.observations->arbitrary_memory_results[0] = false;
    EXPECT_NE(roots(p, 2, {PlaceholderFile::Vector, 6}).find("origin=launch-input word=s12"),
              std::string::npos);
}

TEST(PlaceholderOrigins, AScalarLayoutDoesNotInventSpecialRegisterInitialization) {
    const auto p = program({0x7e0c027cu, 0x7d840d06u, 0xbf810000u});
    EXPECT_EQ(roots(p, 1, {PlaceholderFile::Vector, 6}),
              "origin=unknown-launch word=s124 at=entry");
}

TEST(PlaceholderOrigins, AnUninventoriedImageAddressDoesNotBecomeAnUnloadedWord) {
    auto p = program({0xf0840309u, 0x00820604u, 0x7d840d06u, 0xbf810000u});
    ASSERT_EQ(p.instructions.front().opcode, 0xa1u);   // reserved: its address words are unknown
    p.observations->genuine_resources[0] = true;
    auto text = roots(p, 2, {PlaceholderFile::Vector, 6});
    EXPECT_NE(text.find("origin=unmodelled-transfer word=v6 at=0"), std::string::npos);
    EXPECT_EQ(text.find("origin=unloaded"), std::string::npos);
    p.observations->image_addresses[0] = {4, 5};
    text = roots(p, 2, {PlaceholderFile::Vector, 6});
    EXPECT_NE(text.find("origin=unloaded word=v4 at=entry"), std::string::npos);
    EXPECT_NE(text.find("origin=unloaded word=v5 at=entry"), std::string::npos);
    EXPECT_EQ(text.find("origin=unmodelled-transfer"), std::string::npos);
}

TEST(PlaceholderOrigins, ARefusalWithNoMissingInputNamesTheLostDefinition) {
    const auto p = program({0x7e0c0281u, 0x7d840d06u, 0xbf810000u});
    EXPECT_EQ(roots(p, 1, {PlaceholderFile::Vector, 6}), "origin=lost-definition word=v6 at=1");
}

TEST(PlaceholderOrigins, PublicUnloadedScalarReadIsAdmittedWithoutAStaleRefusal) {
    const std::vector<uint32_t> words{0x7e0c023cu, 0x7d840d06u, 0xbf810000u};
    ComputeShaderConfig config;
    config.local_x = config.wave_size = config.native_subgroup_size = 64;
    prosper::test::complete_compute_launch(config);
    constexpr uint64_t address = 0x5497a00100ull;
    EXPECT_FALSE(recompile_compute(words.data(), words.size(), nullptr, config,
                                   {RecompileDiagnosticStage::Compute, address})
                     .empty());
    const auto reason = last_terminal_reject_reason(address);
    EXPECT_TRUE(reason.empty()) << reason;
}

TEST(PlaceholderOrigins, PublicUnknownScalarLaunchRemainsUnknown) {
    const std::vector<uint32_t> words{0x7e0c023cu, 0x7d840d06u, 0xbf810000u};
    ComputeShaderConfig config;
    config.local_x = config.wave_size = config.native_subgroup_size = 64;
    constexpr uint64_t address = 0x5497a00200ull;
    EXPECT_TRUE(recompile_compute(words.data(), words.size(), nullptr, config,
                                  {RecompileDiagnosticStage::Compute, address})
                    .empty());
    const auto reason = last_terminal_reject_reason(address);
    EXPECT_NE(reason.find("fabricated-fresh-mask-source"), std::string::npos) << reason;
    EXPECT_NE(reason.find("origin=unknown-launch word=s60 at=entry"), std::string::npos) << reason;
}

TEST(PlaceholderOrigins, PublicUnsuppliedBarycentricsNameTheLaunchInput) {
    const std::vector<uint32_t> words{0x7e0c0300u, 0x7d840d06u, 0x7e000280u,
                                      0xf800080fu, 0u,          0xbf810000u};
    PixelSystemInputMapping inputs;
    inputs.ena = inputs.addr = 1; // hardware loads perspective sample I/J; this shell does not
    constexpr uint64_t address = 0x5497a00300ull;
    EXPECT_TRUE(recompile_fragment(words.data(), words.size(), nullptr, &inputs, UINT32_MAX,
                                   nullptr, false, {RecompileDiagnosticStage::Fragment, address})
                    .empty());
    const auto reason = last_terminal_reject_reason(address);
    EXPECT_NE(reason.find("fabricated-fresh-mask-source"), std::string::npos) << reason;
    EXPECT_NE(reason.find("origin=launch-input word=v0 at=entry"), std::string::npos) << reason;
}

TEST(PlaceholderOrigins, PublicNativeInputPublicationDoesNotChargeItsEncodedParameterField) {
    const std::vector<uint32_t> words{0xc8020002u, 0x7da40080u, 0xc81a0402u, 0xbefe04c1u,
                                      0x7e1002fau, 0xff080006u, 0x7d841108u, 0xf800080fu,
                                      0x08080808u, 0xbf810000u};
    PixelSystemInputMapping inputs;
    inputs.ena = inputs.addr = 0x87; // v6 is the genuinely unsupplied LINE_STIPPLE word
    constexpr uint64_t address = 0x5497a00700ull;
    EXPECT_TRUE(recompile_fragment(words.data(), words.size(), nullptr, &inputs, UINT32_MAX,
                                   nullptr, false, {RecompileDiagnosticStage::Fragment, address})
                    .empty());
    const auto reason = last_terminal_reject_reason(address);
    EXPECT_NE(reason.find("fabricated-fresh-mask-source"), std::string::npos) << reason;
    EXPECT_NE(reason.find("origin=launch-input word=v6 at=entry"), std::string::npos) << reason;
    EXPECT_EQ(reason.find("origin=launch-input word=v2 at=entry"), std::string::npos) << reason;
}

TEST(PlaceholderOrigins, AWave32MaskWriteDoesNotEraseTheUnwrittenNumericHighWord) {
    auto p = program({0xd4c2000eu, 0x00020100u, 0x7d840d06u, 0xbf810000u});
    p.wave_size = 32;
    p.loaded_scalars.insert(15);
    EXPECT_EQ(roots(p, 2, {PlaceholderFile::Scalar, 15}), "origin=launch-input word=s15 at=entry");
}

TEST(PlaceholderOrigins, ARelativeReadMustVisitTheSelectedWordBeyondItsEncodedBase) {
    auto p = program({0xbefc0381u, 0x7e0c8704u, 0x7d840d06u, 0xbf810000u});
    p.vectors.push_back({5, 0, 0, LaunchVgprState::Unsupplied});
    const auto broad = roots(p, 2, {PlaceholderFile::Vector, 6});
    EXPECT_NE(broad.find("origin=launch-input word=v5 at=entry"), std::string::npos);
    p.observations->relative_words[1] = {5};
    EXPECT_EQ(roots(p, 2, {PlaceholderFile::Vector, 6}), "origin=launch-input word=v5 at=entry");
}

TEST(PlaceholderOrigins, ImplicitVccWritersDoNotInventAnEntryConditionInput) {
    for (const auto word : {0x7d840100u, 0x500c0100u}) {
        // ADDC consumes old VCC; seed it with a genuine comparison first.
        const auto p = program({0x7d840100u, word, 0xbf810000u});
        for (int reg : {106, 107})
            EXPECT_EQ(roots(p, 2, {PlaceholderFile::Scalar, reg}),
                      "origin=lost-definition word=s" + std::to_string(reg) + " at=2");
    }
}

TEST(PlaceholderOrigins, AWorkLimitReportsAnIncompleteTraceInsteadOfUnloaded) {
    const auto p = program({0xbe8a033cu, 0xbe8b030au, 0xbf810000u});
    const detail::PlaceholderOriginTrace trace(p);
    const auto text =
        format_placeholder_origins(trace.before(2, {{PlaceholderFile::Scalar, 11}}, 1));
    EXPECT_EQ(text, "origin=trace-budget word=s11 at=2");
}

TEST(PlaceholderOrigins, TheRootThatRefusesIsNamedBeforeManyUnloadedOnes) {
    PlaceholderRoots many;
    for (int reg = 0; reg < 20; ++reg)
        many.insert({PlaceholderOrigin::Unloaded, {PlaceholderFile::Vector, reg}, UINT32_MAX});
    many.insert({PlaceholderOrigin::UnprovedMemoryResult, {PlaceholderFile::Vector, 99}, 7});
    const std::string text = format_placeholder_origins(many);
    EXPECT_TRUE(
        text.starts_with("origin=unproved-memory-result word=v99 at=7;origin=unloaded word=v0"))
        << text;
    EXPECT_TRUE(text.ends_with("word=v7 at=entry;unloaded-more=12")) << text;
}

TEST(PlaceholderOrigins, AMissingInstructionIsNamedInsteadOfInventingALaunchRoot) {
    const auto p = program({0xbf810000u});
    EXPECT_EQ(roots(p, 99, {PlaceholderFile::Scalar, 10}), "origin=unreachable word=s10 at=99");
}

TEST(PlaceholderOrigins, AnUnrecordedOptionalScalarLaunchWordRemainsUnknown) {
    auto p = program({0x7d840d06u, 0xbf810000u});
    p.loaded_scalars = {0, 1};
    p.supplied_scalars = {0, 1};
    EXPECT_EQ(roots(p, 0, {PlaceholderFile::Scalar, 2}), "origin=unknown-launch word=s2 at=entry");
    EXPECT_EQ(roots(p, 0, {PlaceholderFile::Scalar, 3}), "origin=unloaded word=s3 at=entry");
}

// The user words and a few system words are all that the hardware puts into a pixel wave's SGPRs.
TEST(PlaceholderOrigins, APixelLaunchLoadsNoSgprFarBehindItsUserWords) {
    constexpr uint32_t kEnd[] = {0xbf810000u};
    std::vector<Rdna2Inst> ins;
    rdna2_walk(kEnd, 1, ins);
    const auto root = [&](const PixelParameterLaunch* launch, int reg) {
        RegState rs;
        seed_placeholder_origins(rs, ins, nullptr, true);
        configure_pixel_placeholder_origins(rs, {}, true, launch);
        return roots(*rs.placeholder_origin_program, 0, {PlaceholderFile::Scalar, reg});
    };
    EXPECT_EQ(root(nullptr, 40), "origin=unknown-launch word=s40 at=entry");
    EXPECT_EQ(root(nullptr, 41), "origin=unloaded word=s41 at=entry");
    EXPECT_EQ(root(nullptr, 106), "origin=unloaded word=s106 at=entry");
    PixelParameterLaunch two_words;
    two_words.available = true;
    two_words.value = 2u << 1u;   // USER_SGPR = 2, so PRIM_MASK is s2
    EXPECT_EQ(root(&two_words, 2), "origin=launch-input word=s2 at=entry");
    EXPECT_EQ(root(&two_words, 10), "origin=unknown-launch word=s10 at=entry");
    EXPECT_EQ(root(&two_words, 11), "origin=unloaded word=s11 at=entry");
}

TEST(PlaceholderOrigins, AWave32CarryDoesNotReadTheNumericVccHighWord) {
    auto p = program({0x500c0108u, 0xbf810000u});
    ASSERT_EQ(p.instructions.front().opcode, 0x28u);
    ASSERT_EQ(p.instructions.front().src[0].kind, OperandKind::VGPR);
    ASSERT_EQ(p.instructions.front().src[0].value, 8);
    p.wave_size = 32;
    p.supplied_scalars.insert(106);
    EXPECT_EQ(roots(p, 1, {PlaceholderFile::Vector, 6}), "origin=unloaded word=v8 at=entry");
    RegState rs;
    rs.vector_wave_size = 32;
    rs.vreg[0] = rs.sreg[106] = 1;
    rs.placeholder_origin_program = std::make_shared<PlaceholderOriginProgram>(p);
    EXPECT_EQ(fresh_placeholder_origins(rs, p.instructions.front()),
              "origin=unloaded word=v8 at=entry");
    p.wave_size = 64;
    EXPECT_NE(roots(p, 1, {PlaceholderFile::Vector, 6}).find("origin=unloaded word=s107"),
              std::string::npos);
}

TEST(PlaceholderOrigins, ADynamicSpillWriteMayLeaveTheQueriedFixedSlotUnwritten) {
    const auto p = [] {
        auto value = program({0xd7610014u, 1u | (1u << 9u), 0xbf810000u});
        EXPECT_EQ(value.instructions.front().src[1].kind, OperandKind::SGPR);
        value.supplied_scalars.insert(1);
        return value;
    }();
    EXPECT_EQ(roots(p, 2, {PlaceholderFile::Spill, 20, 3}),
              "origin=spill word=spill-v20:3 at=entry;origin=unloaded word=v20 at=entry");
}

// s_cbranch_scc1 +2 around v_writelane_b32 v20, s1, <lane>; v_readlane_b32 s4, v20, 3.
TEST(PlaceholderOrigins, AWayAroundTheStoreFindsTheRegisterAsItWasLaunched) {
    const auto reload = [](uint32_t lane) {
        auto p = program({0xbf850002u, 0xd7610014u, 1u | ((0x80u + lane) << 9u), 0xd7600004u,
                          0x00010714u, 0xbf810000u});
        p.supplied_scalars.insert(1);
        return roots(p, 3, {PlaceholderFile::Spill, 20, 3});
    };
    EXPECT_EQ(reload(3), "origin=unloaded word=v20 at=entry");
    EXPECT_EQ(reload(2), "origin=spill word=spill-v20:3 at=entry;origin=unloaded word=v20 at=entry")
        << "nothing stores lane 3";
    // s4 = lane 3 of v20; lane 3 of v20 = s1: the store comes after the reload.
    auto late = program({0xd7600004u, 0x00010714u, 0xd7610014u, 1u | (0x83u << 9u), 0xbf810000u});
    late.supplied_scalars.insert(1);
    EXPECT_EQ(roots(late, 0, {PlaceholderFile::Spill, 20, 3}),
              "origin=spill word=spill-v20:3 at=entry;origin=unloaded word=v20 at=entry");
}

// No program can know the word that one numbered lane has of an interpolated input.
TEST(PlaceholderOrigins, ALaneOfAnInterpolatedInputIsAsUnknownAsALaunchedOne) {
    const auto reload = [](uint32_t before) {
        // lane 3 of v20 = s1; `before`; s4 = lane 3 of v20
        auto p = program(
            {0xd7610014u, 1u | (0x83u << 9u), before, 0xd7600004u, 0x00010714u, 0xbf810000u});
        p.supplied_scalars.insert(1);
        return roots(p, 3, {PlaceholderFile::Spill, 20, 3});
    };
    EXPECT_EQ(reload(0xc8500c02u),
              "origin=unloaded word=spill-v20:3 at=2");   // v_interp_mov_f32 v20
    EXPECT_EQ(reload(0x7e280287u), "origin=spill word=spill-v20:3 at=2");   // v_mov_b32 v20, 7
}

TEST(PlaceholderOrigins, AnUnmatchedLoopEdgeDoesNotInferAnUnloadedRootFromTheHeader) {
    const auto p = program({0xbe8a033cu, 0xbf810000u});
    const RegState rs;
    EXPECT_EQ(loop_placeholder_origins(rs, 0, {10}, &p),
              "origin=unmodelled-transfer word=s10 at=0");
}

// The LDS of a program that only spills into it: a reload is the lane's last spill, and before one it
// is what the wave found in its memory.
TEST(PlaceholderOrigins, AReloadReadsTheSpillsOfItsOwnSlot) {
    const auto text = [](const std::vector<uint32_t>& code) {
        const auto p = program(code);
        return roots(p, p.instructions.back().pc, {PlaceholderFile::Vector, 6});
    };
    EXPECT_EQ(text({0xbefc0380u, 0xdac40000u, 0x06000000u, 0xbf810000u}),
              "origin=unloaded word=addtid-slot-0 at=entry");
    // A spill under the launch EXEC may leave the slot of a lane that is off, so both answer.
    const auto spilled = text({0xbefc0380u, 0xdac00100u, 0x00000500u, 0xdac00000u, 0x00000700u,
                               0xdac40000u, 0x06000000u, 0xbf810000u});
    EXPECT_NE(spilled.find("word=v7 at=entry"), std::string::npos) << spilled;
    EXPECT_EQ(spilled.find("word=v5"), std::string::npos) << "another slot: " << spilled;
    // Another access that reaches the slot: nothing is claimed about its content.
    for (const uint32_t other : {0xdac00004u, 0xd8340000u}) {   // offset 4; ds_write_b32
        const auto shared =
            text({0xbefc0380u, other, 0x00000500u, 0xdac40000u, 0x06000000u, 0xbf810000u});
        EXPECT_NE(shared.find("origin=unproved-memory-result word=v6 at=3"), std::string::npos)
            << shared;
    }
}

TEST(PlaceholderOrigins, AWordBeyondThePhysicalVectorFileIsNotAnUnloadedRegister) {
    const auto p = program({0xbf810000u});
    EXPECT_EQ(roots(p, 0, {PlaceholderFile::Vector, 256}),
              "origin=unmodelled-transfer word=v256 at=entry");
}

TEST(PlaceholderOrigins, AnAtomicResultDoesNotInheritOnlyItsUnloadedAddress) {
    auto p = program({0xd8800000u, 0x06000007u, 0x7d840d06u, 0xbf810000u});
    p.observations->arbitrary_memory_results[0] = false;
    const auto text = roots(p, 2, {PlaceholderFile::Vector, 6});
    EXPECT_NE(text.find("origin=unproved-memory-result word=v6 at=0"), std::string::npos) << text;
    EXPECT_NE(text.find("origin=unloaded word=v7 at=entry"), std::string::npos) << text;
}

// buffer_atomic_add v6, v0, s[4:7], 0 idxen glc: it returns what memory held, as a load does.
TEST(PlaceholderOrigins, AReturningBufferAtomicHasALoadsContract) {
    const auto contract = [](uint32_t word, bool descriptor, bool address) {
        // Indexed by v0, which the launch loads, or by v9, which nothing writes.
        const std::vector<uint32_t> words{word, address ? 0x80010600u : 0x80010609u, 0xbf810000u};
        auto p = std::make_shared<PlaceholderOriginProgram>(program(words));
        RegState rs;
        rs.placeholder_origin_program = p;
        for (int reg = 4; reg < 8; ++reg) {
            rs.sreg[reg] = 1;
            if (!descriptor) rs.sreg_merge_placeholder.insert(reg);
        }
        ScalarSourceMarks source;
        source.placeholder = !address;
        const SpirvCompute b;
        note_placeholder_memory_contract(b, rs, p->instructions.front(), source);
        return p->observations->arbitrary_memory_results.at(0);
    };
    EXPECT_TRUE(contract(0xe0c86000u, true, true));
    EXPECT_FALSE(contract(0xe0c86000u, false, true));
    EXPECT_TRUE(contract(0xe0c86000u, true, false));   // its buffer's bounds hold wherever it lands
    EXPECT_TRUE(contract(0xe0302000u, true, false));
}

// v9 = 0 in lane 0 alone, then an atomic in every lane. The contract is about the buffer; the trace
// follows the address, and finds a store that was lost.
TEST(PlaceholderOrigins, TheAddressOfAnAtomicIsFollowed) {
    const auto result_roots = [](std::vector<uint32_t> words) {
        words.insert(words.end(), {0xbefe0481u, 0x7e120280u, 0xbefe04c1u});
        words.insert(words.end(), {0xe0c86000u, 0x80010609u, 0xbf810000u});
        auto p = std::make_shared<PlaceholderOriginProgram>(program(words));
        RegState rs;
        rs.placeholder_origin_program = p;
        for (int reg = 4; reg < 8; ++reg) rs.sreg[reg] = 1;
        ScalarSourceMarks source;
        source.placeholder = true;
        const auto& atomic = p->instructions[p->instructions.size() - 2];
        note_placeholder_memory_contract(SpirvCompute{}, rs, atomic, source);
        EXPECT_TRUE(p->observations->arbitrary_memory_results.at(atomic.pc));
        return roots(*p, p->instructions.back().pc, {PlaceholderFile::Vector, 6});
    };
    const auto known = result_roots({});
    EXPECT_NE(known.find("origin=unloaded word=v9 at=entry"), std::string::npos) << known;
    EXPECT_EQ(known.find("origin=spill"), std::string::npos) << known;
    // v20[1] = 0; s40 = v20[3], whose store was lost; v9 = s40
    const auto lost =
        result_roots({0xd7610014u, 0x00010280u, 0xd7600028u, 0x00010714u, 0x7e120228u});
    EXPECT_NE(lost.find("origin=spill word=spill-v20:3"), std::string::npos) << lost;
}

// A V# built with s_getpc_b64 has no captured words, and a table folded into the program needs none.
TEST(PlaceholderOrigins, ALoadFromATableInsideTheProgramHasNoDescriptor) {
    const auto contract = [](uint32_t table_pc) {
        auto p = std::make_shared<PlaceholderOriginProgram>(
            program({0xe0302000u, 0x80010600u, 0xbf810000u}));
        RegState rs;
        rs.placeholder_origin_program = p;
        for (int reg = 4; reg < 8; ++reg) rs.sreg_merge_placeholder.insert(reg);
        rs.mubuf_pcrel_tables[table_pc] = {1, 2, 3};
        note_placeholder_memory_contract(SpirvCompute{}, rs, p->instructions.front(), {});
        return p->observations->arbitrary_memory_results.at(0);
    };
    EXPECT_TRUE(contract(0));
    EXPECT_FALSE(contract(8));
}

// ds_read_b32 v6, v0: the lanes that load hold the address; what the others hold does not matter.
TEST(PlaceholderOrigins, AnLdsReadNeedsItsAddressInTheReadingLanes) {
    const auto contract = [](uint32_t written_under) {
        auto p = std::make_shared<PlaceholderOriginProgram>(
            program({0xd8d80000u, 0x06000000u, 0xbf810000u}));
        RegState rs;
        rs.placeholder_origin_program = p;
        rs.exec = 7;
        ScalarSourceMarks address;
        address.placeholder = address.hard = true;
        address.outside_exec = written_under;
        note_placeholder_memory_contract(SpirvCompute{}, rs, p->instructions.front(), address);
        return p->observations->arbitrary_memory_results.at(0);
    };
    EXPECT_TRUE(contract(7));
    EXPECT_FALSE(contract(8));
    EXPECT_FALSE(contract(0));
}

// ds_read_addtid_b32 v6: the address is M0 and the lane, so a compute program that knows M0 has the
// word, and the trace goes on to M0. A pixel program has no such memory (its slots are spills).
TEST(PlaceholderOrigins, ALaneSlotReadOwesOnlyM0) {
    const auto contract = [](bool compute, bool lost_m0) {
        auto p = std::make_shared<PlaceholderOriginProgram>(
            program({0xdac40000u, 0x06000000u, 0xbf810000u}));
        RegState rs;
        rs.placeholder_origin_program = p;
        rs.sreg[124] = 5;
        if (lost_m0) rs.sreg_merge_placeholder.insert(124);
        SpirvCompute b;
        b.is_compute = compute;
        note_placeholder_memory_contract(b, rs, p->instructions.front(), {});
        return p->observations->arbitrary_memory_results.at(0);
    };
    EXPECT_TRUE(contract(true, false));
    EXPECT_FALSE(contract(true, true));
    EXPECT_FALSE(contract(false, false));
    auto p = program({0xdac40000u, 0x06000000u, 0xd8340000u, 0x00000500u, 0xbf810000u});
    p.observations->arbitrary_memory_results[0] = true;
    EXPECT_EQ(roots(p, 2, {PlaceholderFile::Vector, 6}).find("unmodelled-transfer"),
              std::string::npos);
    EXPECT_NE(roots(p, 2, {PlaceholderFile::Vector, 6}).find("word=s124 at=entry"),
              std::string::npos);
}

// image_atomic_add v6, v[0:1], s[8:15] glc returns the texel it found, as the buffer atomic does.
TEST(PlaceholderOrigins, AReturningImageAtomicHasALoadsContract) {
    const auto contract = [](uint32_t word, bool descriptor) {
        auto p =
            std::make_shared<PlaceholderOriginProgram>(program({word, 0x00020600u, 0xbf810000u}));
        RegState rs;
        rs.placeholder_origin_program = p;
        for (int reg = 8; reg < 16; ++reg) {
            rs.sreg[reg] = 1;
            if (!descriptor) rs.sreg_merge_placeholder.insert(reg);
        }
        note_placeholder_memory_contract(SpirvCompute{}, rs, p->instructions.front(), {});
        return p->observations->arbitrary_memory_results.at(0);
    };
    EXPECT_TRUE(contract(0xf0442108u, true));
    EXPECT_FALSE(contract(0xf0442108u, false));
    EXPECT_FALSE(contract(0xf0440108u, true));   // without glc it returns nothing
}

// v9 = 0 in lane 0 alone; ds_swizzle_b32 v6, v9 (rotate) hands each lane the word of another one.
TEST(PlaceholderOrigins, ASwizzleTakesTheWordOfAnyLane) {
    const auto p = program({0xbefe0481u, 0x7e120280u, 0xd8d4c080u, 0x06000009u, 0xbf810000u});
    ASSERT_EQ(p.instructions[2].opcode, kDsOpcodeSwizzleB32);
    EXPECT_EQ(roots(p, 4, {PlaceholderFile::Vector, 6}),
              "origin=unloaded word=v6 at=entry;origin=unloaded word=v9 at=entry");
}

// ds_bpermute_b32 v6, v9, v8: the word is another lane's v8, and v9 says whose.
TEST(PlaceholderOrigins, ABpermuteTakesTheWordOfTheLaneItsAddressPicks) {
    const auto p =
        program({0x7e100280u, 0xbefe0481u, 0x7e120280u, 0xdacc0000u, 0x06000809u, 0xbf810000u});
    ASSERT_EQ(p.instructions[3].opcode, kDsOpcodeBpermuteB32);
    EXPECT_EQ(roots(p, 5, {PlaceholderFile::Vector, 6}),
              "origin=unloaded word=v6 at=entry;origin=unloaded word=v9 at=entry");
}

// s_ff1_i32_b64 s2, s[4:5]: a saved EXEC has no numbers for its halves, and the scan needs none.
TEST(PlaceholderOrigins, AScanOfAWholeLaneMaskOwesNoHalf) {
    const auto scan = program({0xbe821404u, 0xbf810000u}).instructions.front();
    RegState rs;
    rs.vector_wave_size = 64;
    rs.absent_sgpr_reads_fabricated_zero = true;
    EXPECT_TRUE(scalar_source_marks(rs, scan).placeholder);
    rs.sreg_bool[4] = 7;
    EXPECT_FALSE(scalar_source_marks(rs, scan).placeholder);
    rs.sreg_merge_placeholder.insert(5);   // a path that had something else there
    EXPECT_TRUE(scalar_source_marks(rs, scan).placeholder);
}

// The parts of a trace that do not change are kept with the program, for as long as they describe it.
TEST(PlaceholderOrigins, AProgramLaunchedWithOtherLanesIsTracedAnew) {
    auto p = program({0x7e0c0280u, 0x7d840d06u, 0xbf810000u});   // v_mov_b32 v6, 0
    const PlaceholderWord word{PlaceholderFile::Vector, 6};
    for (const bool full : {true, false, true}) {
        p.entry_full_exec = full;
        EXPECT_EQ(roots(p, 1, word), full ? "origin=lost-definition word=v6 at=1"
                                          : "origin=unloaded word=v6 at=entry");
    }
}

TEST(PlaceholderOrigins, ABufferBindingDoesNotSupplyItsScalarOffset) {
    auto p = program({0xe0302000u, 0x00030604u, 0x7d840d06u, 0xbf810000u});
    p.observations->genuine_resources[0] = true;
    p.observations->arbitrary_memory_results[0] = true;
    const auto text = roots(p, 2, {PlaceholderFile::Vector, 6});
    EXPECT_NE(text.find("origin=unknown-launch word=s0 at=entry"), std::string::npos) << text;
    EXPECT_NE(text.find("origin=unloaded word=v4 at=entry"), std::string::npos) << text;
}

TEST(PlaceholderOrigins, ScalarLoadPublicationCannotAuthenticateAMissingResult) {
    auto p = std::make_shared<PlaceholderOriginProgram>(
        program({0xf4200502u, 0xfa000000u, 0xbf810000u}));
    RegState rs;
    SpirvCompute b;
    rs.placeholder_origin_program = p;
    const auto& in = p->instructions.front();
    note_placeholder_scalar_load(b, rs, in);
    EXPECT_FALSE(p->observations->native_inputs.contains(0));
    rs.sreg[20] = 0;
    note_placeholder_scalar_load(b, rs, in);
    EXPECT_FALSE(p->observations->native_inputs.contains(0));
    rs.sreg[20] = 1;
    rs.sreg_merge_placeholder.insert(20);
    note_placeholder_scalar_load(b, rs, in);
    EXPECT_FALSE(p->observations->native_inputs.contains(0));
    rs.sreg_merge_placeholder.clear();
    note_placeholder_scalar_load(b, rs, in);
    EXPECT_FALSE(p->observations->native_inputs.contains(0))
        << "every observed path must supply it";
    p->observations =
        std::make_shared<PlaceholderOriginObservations>(); // fresh producing attempt
    note_placeholder_scalar_load(b, rs, in);
    EXPECT_TRUE(p->observations->native_inputs.contains(0));
    rs.sreg_merge_placeholder.insert(20);
    note_placeholder_scalar_load(b, rs, in);
    EXPECT_FALSE(p->observations->native_inputs.contains(0));
}

namespace {
// A loop over registers that each take what the next one held, with an indexed read in it.
std::vector<uint32_t> rotating_registers(uint32_t count) {
    std::vector<uint32_t> words;
    words.reserve(count + 4);
    for (uint32_t reg = 8; reg < 8 + count; ++reg)
        words.push_back(0x7e000300u | reg << 17u | (reg + 1));   // v_mov_b32 vN, vN+1
    words.push_back(0x7e008708u);   // v_movrels_b32 v0, v8
    words.push_back(0xbf850000u | (0xffffu - count - 1u));   // s_cbranch_scc1 to the start
    words.push_back(0x7d840d06u);
    words.push_back(0xbf810000u);
    return words;
}
}   // namespace

TEST(PlaceholderOrigins, KeptAnswersAreTheOnesAFreshTraceGives) {
    constexpr uint32_t kCount = 24;
    const auto words = rotating_registers(kCount);
    const auto kept = program(words);
    const auto compare = [&] {
        for (uint32_t pc : {kCount, kCount + 1u, kCount / 2u, kCount + 2u})
            for (int reg = 0; reg < 40; ++reg) {
                auto fresh = program(words);
                *fresh.observations = *kept.observations;
                const PlaceholderWord word{PlaceholderFile::Vector, reg};
                ASSERT_EQ(placeholder_roots_before(kept, pc, {word}),
                          placeholder_roots_before(fresh, pc, {word}))
                    << "v" << reg << " at " << pc;
            }
    };
    const auto reaches_v40 = [&] {
        return placeholder_roots_before(kept, kCount + 1, {{PlaceholderFile::Vector, 0}})
            .contains({PlaceholderOrigin::Unloaded, {PlaceholderFile::Vector, 40}});
    };
    compare();
    EXPECT_TRUE(reaches_v40());
    // Emitting the indexed read bounds what it can select.
    kept.observations->relative_words[kCount] = {8, 9};
    kept.observations->changed(kCount);
    compare();
    EXPECT_FALSE(reaches_v40());
}

// The same where the emitter learns about one load at a time, in the middle of a loop.
TEST(PlaceholderOrigins, KeptAnswersFollowEveryLoadTheEmitterDescribes) {
    // NOLINTNEXTLINE(bugprone-random-generator-seed): the same programs every time
    std::mt19937 random(20261231);
    const auto any = [&](uint32_t below) { return static_cast<uint32_t>(random() % below); };
    size_t walked_again = 0;
    for (int round = 0; round < 100; ++round) {
        std::vector<uint32_t> words = {0xbf800000u};   // s_nop, which the loop leaves out
        for (int i = 0; i < 14; ++i) switch (any(5)) {
                case 4:
                    words.push_back(0x7e000500u | any(12) << 17u | any(8));
                    break;   // v_readfirstlane
                case 0: words.push_back(0x7e000300u | any(8) << 17u | any(8)); break;   // v_mov_b32
                case 1:   // v_add_nc_u32
                    words.push_back(0x4a000100u | any(8) << 17u | any(8) << 9u | any(8));
                    break;
                case 2:
                    words.push_back(0xbe800300u | any(12) << 16u | any(12));
                    break;   // s_mov_b32
                default:   // buffer_load_dword vD, vI, s[4N:4N+3], 0 idxen
                    words.push_back(0xe0302000u);
                    words.push_back(0x80000000u | any(3) << 16u | any(8) << 8u | any(8));
            }
        words.push_back(0xbf840000u | (0x10000u - static_cast<uint32_t>(words.size())));   // loop
        words.push_back(0x7d840d06u);
        words.push_back(0xbf810000u);
        const auto kept = program(words);
        std::vector<uint32_t> loads;
        for (const auto& in : kept.instructions)
            if (in.fmt == Rdna2Format::MUBUF) loads.push_back(in.pc);
        for (const uint32_t pc : loads)
            if (any(2)) kept.observations->genuine_resources[pc] = true;
        const uint32_t end = static_cast<uint32_t>(words.size()) - 2;
        const auto compare = [&] {
            for (int reg = 0; reg < 8; ++reg) {
                auto fresh = program(words);
                *fresh.observations = *kept.observations;
                const PlaceholderWord word{PlaceholderFile::Vector, reg};
                ASSERT_EQ(placeholder_roots_before(kept, end, {word}),
                          placeholder_roots_before(fresh, end, {word}))
                    << "round " << round << " v" << reg;
            }
        };
        compare();
        for (int change = 0; change < 40 && !loads.empty(); ++change) {
            const uint32_t pc = loads[any(static_cast<uint32_t>(loads.size()))];
            if (any(2))
                kept.observations->genuine_resources[pc] = any(2) != 0;
            else
                kept.observations->arbitrary_memory_results[pc] = any(2) != 0;
            kept.observations->changed(pc);
            const size_t before = kept.trace_memo->walked();
            compare();
            if (HasFatalFailure()) return;
            walked_again += kept.trace_memo->walked() - before;
        }
    }
    EXPECT_GT(walked_again, 0u) << "no change had to be followed";
}

TEST(PlaceholderOrigins, AskingForEveryRegisterWalksTheProgramOnce) {
    const auto p = program(rotating_registers(100));
    const detail::PlaceholderOriginTrace trace(p);
    for (int reg = 8; reg < 108; ++reg) trace.before(100, {{PlaceholderFile::Vector, reg}});
    const size_t once = p.trace_memo->walked();
    for (int reg = 8; reg < 108; ++reg) trace.before(100, {{PlaceholderFile::Vector, reg}});
    EXPECT_EQ(p.trace_memo->walked(), once);
    // One walk each would be a hundred times the program.
    EXPECT_LT(once, 1000u);
}
