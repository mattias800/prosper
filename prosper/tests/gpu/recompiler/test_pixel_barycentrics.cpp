// #5519: a pixel program that reads I or J as a register gets it from BaryCoordKHR, when the device
// has it. A program that only feeds them to VINTRP keeps the module it had.
#include "gpu/recompiler/fragment_barycentrics.hpp"

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include "gpu/recompiler/rdna2_launch_word_use.hpp"
#include "fixtures/pixel_barycentrics.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
using namespace prosper::test::pixel_barycentrics;
using Offered = PixelBarycentrics;

std::vector<Rdna2Inst> decode(Words code) {
    if (code.empty() || code.back() != kEnd) code.push_back(kEnd);
    std::vector<Rdna2Inst> instructions;
    EXPECT_EQ(rdna2_walk(code.data(), code.size(), instructions), code.size());
    return instructions;
}
bool reads_i(const Words& code) {
    const auto program = decode(code);
    return InterpolationWordUse(program).reads_entry_word(0);
}
Words compile(const Words& code, const PixelSystemInputMapping& inputs, uint64_t address) {
    return recompile_fragment(code.data(), code.size(), nullptr, &inputs, UINT32_MAX, nullptr, true,
                              {RecompileDiagnosticStage::Fragment, address});
}
// Operand words of every instruction `opcode`, in module order.
std::vector<Words> instructions_of(const Words& spirv, uint32_t opcode) {
    std::vector<Words> found;
    for (size_t at = 5; at < spirv.size(); at += std::max(spirv[at] >> 16, 1u))
        if ((spirv[at] & 0xffffu) == opcode)
            found.emplace_back(spirv.begin() + static_cast<std::ptrdiff_t>(at) + 1,
                               spirv.begin() + static_cast<std::ptrdiff_t>(at + (spirv[at] >> 16)));
    return found;
}
bool declares_capability(const Words& spirv, uint32_t capability) {
    const auto all = instructions_of(spirv, 17);
    return std::any_of(all.begin(), all.end(),
                       [&](const Words& words) { return words.at(0) == capability; });
}
// The BuiltIns 5286 (BaryCoordKHR) and 5287 (BaryCoordNoPerspKHR) that the module decorates.
std::vector<uint32_t> barycentric_builtins(const Words& spirv) {
    std::vector<uint32_t> found;
    for (const auto& words : instructions_of(spirv, 71))   // OpDecorate
        if (words.size() == 3 && words[1] == 11 && (words[2] == 5286 || words[2] == 5287))
            found.push_back(words[2]);
    return found;
}
bool decorates(const Words& spirv, uint32_t decoration) {
    const auto all = instructions_of(spirv, 71);
    return std::any_of(all.begin(), all.end(),
                       [&](const Words& words) { return words.at(1) == decoration; });
}
constexpr uint32_t kSampleDecoration = 17, kCentroidDecoration = 16;
constexpr uint32_t kSampleRateShading = 35, kFragmentBarycentric = 5284;
}   // namespace

TEST(PixelBarycentricUse, InterpolationInstructionsAreNotReaders) {
    EXPECT_FALSE(reads_i({}));
    EXPECT_FALSE(reads_i({kInterpP1V0, kInterpP2V0, kReadV0}));
    EXPECT_FALSE(reads_i({0xc8080000u /* v_interp_p1 v2, v0 */, 0xc8090001u}));
    EXPECT_TRUE(reads_i({kReadV0}));
    EXPECT_TRUE(reads_i({kReadV0, kInterpP1V0, kInterpP2V0}));
    EXPECT_TRUE(reads_i({0x7e0c8700u /* v_movrels_b32 v6, v0 */}));
}

TEST(PixelBarycentricUse, LanesOutsideExecKeepTheWord) {
    EXPECT_FALSE(reads_i({kZeroV0, kReadV0}));
    // v_cmpx_lt_u32 31, v3 narrows EXEC without reading v0.
    EXPECT_TRUE(reads_i({0x7da2069fu, kZeroV0, kFullExec, kReadV0}));
    EXPECT_TRUE(reads_i({0x7da2069fu, kInterpP1V0, kInterpP2V0, kFullExec, kReadV0}));
}

// v0 is written under some EXEC and read under another. Only an EXEC that can enable a lane the
// write missed reads the entry word.
TEST(PixelBarycentricUse, OnlyALaneThatTheWriteMissedReadsTheWord) {
    constexpr uint32_t kCmpx = 0x7da2069fu;   // v_cmpx_lt_u32 31, v3
    constexpr uint32_t kSave = 0xbe82047eu, kRestore = 0xbefe0402u;   // s[2:3] = exec and back
    EXPECT_FALSE(reads_i({kCmpx, kZeroV0, kReadV0}));
    EXPECT_FALSE(reads_i({kCmpx, kZeroV0, kCmpx, kReadV0})) << "EXEC only gets smaller";
    EXPECT_FALSE(
        reads_i({kCmpx, kZeroV0, 0xbe84246au /* s_and_saveexec_b64 s[4:5], vcc */, kReadV0}));
    EXPECT_FALSE(reads_i({kCmpx, kZeroV0, 0x87fe6a7eu /* s_and_b64 exec, exec, vcc */, kReadV0}));
    EXPECT_FALSE(reads_i({kCmpx, kZeroV0, 0x8afe6a7eu /* s_andn2_b64 exec, exec, vcc */, kReadV0}));
    EXPECT_FALSE(reads_i({kSave, kCmpx, kRestore, kZeroV0, kReadV0})) << "the write is the last";
    EXPECT_TRUE(reads_i({kSave, kCmpx, kZeroV0, kRestore, kReadV0}));
    EXPECT_TRUE(reads_i({kCmpx, kZeroV0, 0x87fe6a02u /* s_and_b64 exec, s[2:3], vcc */, kReadV0}));
    EXPECT_TRUE(reads_i({kCmpx, kZeroV0, 0x8afe7e6au /* s_andn2_b64 exec, vcc, exec */, kReadV0}));
    EXPECT_TRUE(
        reads_i({kCmpx, kZeroV0, 0xbe84276au /* s_andn2_saveexec_b64 s[4:5], vcc */, kReadV0}));
    // A relative source selects another register, not another lane.
    EXPECT_FALSE(reads_i({kCmpx, kZeroV0, 0x7e0c8702u /* v_movrels_b32 v6, v2 */}));
    // One lane's value can come from outside EXEC.
    EXPECT_TRUE(
        reads_i({kCmpx, kZeroV0, 0xd7600004u, 0x00010b00u /* v_readlane_b32 s4, v0, s5 */}));
}

// A saved copy of the launch EXEC is as good as all ones, also after whole-quad mode. The saved
// copy ends when its register is written, and at a join where one path has none.
TEST(PixelBarycentricUse, ARestoredLaunchExecCoversEveryLane) {
    constexpr uint32_t kCmpx = 0x7da2069fu, kWqm = 0xbefe0a7eu;
    constexpr uint32_t kSave = 0xbe82047eu, kRestore = 0xbefe0402u;   // s[2:3] = exec and back
    constexpr uint32_t kFinal = 0xbefe04c1u;   // s_mov_b64 exec, -1
    constexpr uint32_t kSkipOne = 0xbf840001u;   // s_cbranch_scc0 +1
    EXPECT_FALSE(reads_i({kWqm, kSave, kCmpx, kRestore, kZeroV0, kFinal, kReadV0}));
    EXPECT_FALSE(
        reads_i({kWqm, kSave, kCmpx, kSkipOne, 0xbf800000u, kRestore, kZeroV0, kFinal, kReadV0}));
    EXPECT_TRUE(reads_i({kCmpx, kSave, kRestore, kZeroV0, kFinal, kReadV0}))
        << "the copy is of the narrowed EXEC";
    EXPECT_TRUE(reads_i({kWqm, kSave, kCmpx, 0xbe830380u /* s_mov_b32 s3, 0 */, kRestore, kZeroV0,
                         kFinal, kReadV0}));
    EXPECT_TRUE(reads_i({kCmpx, kSkipOne, kSave, kRestore, kZeroV0, kFinal, kReadV0}));
    // VCC as the saved copy: a compare replaces it without naming it.
    EXPECT_FALSE(reads_i({kWqm, 0xbeea047eu, kCmpx, 0xbefe046au, kZeroV0, kFinal, kReadV0}));
    EXPECT_TRUE(reads_i({kWqm, 0xbeea047eu, kCmpx, 0x7d82069fu /* v_cmp_lt_u32 vcc, 31, v3 */,
                         0xbefe046au, kZeroV0, kFinal, kReadV0}));
}

// Whole-quad mode only adds lanes: every lane that a sample can read was written.
TEST(PixelBarycentricUse, WholeQuadModeLeavesNoLaneBehind) {
    constexpr uint32_t kWqm = 0xbefe0a7eu;   // s_wqm_b64 exec, exec
    const Words sample{0xf0800f08u, 0x00000400u};   // image_sample v[4:7], [v0,v1], s[0:7], s[0:3]
    const auto reads = [&](Words code) {
        code.insert(code.end(), sample.begin(), sample.end());
        return reads_i(code);
    };
    EXPECT_TRUE(reads({kWqm}));
    EXPECT_FALSE(reads({kWqm, kZeroV0}));
    EXPECT_TRUE(reads({kZeroV0})) << "a helper lane is loaded and not enabled at launch";
    EXPECT_TRUE(reads({kZeroV0, kWqm})) << "... and is enabled after the write";
    EXPECT_TRUE(reads({0x88fe6a7eu /* s_or_b64 exec, exec, vcc */, kZeroV0}));
    constexpr uint32_t kWqmVcc = 0xbefe0a6au;   // s_wqm_b64 exec, vcc
    EXPECT_FALSE(reads({kWqmVcc, kZeroV0})) << "a derivative stays inside the quads of EXEC";
    EXPECT_TRUE(reads_i({kWqmVcc, kZeroV0, kFullExec, kReadV0})) << "other quads keep the word";
    // The lanes that a narrower write missed are read again after EXEC grows.
    EXPECT_TRUE(reads({0x7da2069fu /* v_cmpx_lt_u32 31, v3 */, kZeroV0, kWqm}));
}

// The write is in one arm of a branch: the other arm still has the word.
TEST(PixelBarycentricUse, EveryPathMustWriteTheWord) {
    constexpr uint32_t kSkipOne = 0xbf840001u;   // s_cbranch_scc0 +1
    EXPECT_TRUE(reads_i({kSkipOne, kZeroV0, kReadV0}));
    EXPECT_FALSE(reads_i({kZeroV0, kSkipOne, kZeroV0, kReadV0}));
}

// How a pixel program that discards keeps its live lanes: it removes them from a saved mask, enters
// the quads of that mask for its samples and exports under the mask itself. All of it stays inside
// the EXEC of the first write.
TEST(PixelBarycentricUse, ADiscardLeavesNoLaneBehind) {
    constexpr uint32_t kSaveLive = 0xbea4047eu;   // s_mov_b64 s[36:37], exec
    constexpr uint32_t kCompare = 0x7d82069fu;   // v_cmp_lt_u32 vcc, 31, v3
    constexpr uint32_t kRemove = 0x8aa46a24u;   // s_andn2_b64 s[36:37], s[36:37], vcc
    constexpr uint32_t kQuads = 0xbefe0a24u, kLive = 0xbefe0424u;   // exec = wqm(s36), exec = s36
    constexpr uint32_t kWqm = 0xbefe0a7eu;
    EXPECT_FALSE(
        reads_i({kSaveLive, kWqm, kZeroV0, kCompare, kRemove, kQuads, kReadV0, kLive, kReadV0}));
    EXPECT_TRUE(reads_i({kSaveLive, kZeroV0, kCompare, kRemove, kQuads, kReadV0}))
        << "without WQM at the write the helper lanes keep the word";
    EXPECT_TRUE(reads_i({kSaveLive, kWqm, kCompare, kRemove, kQuads, kZeroV0, kFullExec, kReadV0}))
        << "the write itself was under the reduced mask";
}

TEST(PixelBarycentricUse, AnInterpolationWithChangedWeightsIsFound) {
    const auto altered = [](const Words& code) {
        const auto program = decode(code);
        return InterpolationWordUse(program).altered_interpolation();
    };
    constexpr uint32_t kP1V2 = 0xc8080000u, kP2V2 = 0xc8090001u;   // v_interp v2 from v0 / v1
    constexpr uint32_t kShiftI = 0x060000f0u;   // v_add_f32 v0, 0.5, v0
    EXPECT_EQ(altered({kP1V2, kP2V2, kShiftI}), std::nullopt) << "changed after the last use";
    EXPECT_EQ(altered({kShiftI, kP1V2, kP2V2}), 1u);
    EXPECT_EQ(altered({0xbf840001u /* s_cbranch_scc0 +1 */, kShiftI, kP1V2, kP2V2}), 2u);
    EXPECT_EQ(altered({kInterpP1V0, kInterpP2V0}), std::nullopt) << "P2 reads J, not P1's result";
    EXPECT_EQ(altered({0x060202f0u /* v_add_f32 v1, 0.5, v1 */, kP1V2, kP2V2}), 2u);
    const auto shifted = decode({kShiftI, kP1V2, kP2V2});
    EXPECT_TRUE(announce_altered_interpolation(0x55197, shifted));
    EXPECT_FALSE(announce_altered_interpolation(0x55197, shifted));
}

TEST(PixelBarycentricUse, WhatP1LeftIsNotTheEntryWord) {
    // Hardware holds P1's partial result here and the module would hold I.
    EXPECT_FALSE(reads_i({kReadV0, kInterpP1V0, kReadV0}));
    EXPECT_FALSE(reads_i({kReadV0, kInterpP1V0, 0x7da2069fu, kInterpP2V0, kFullExec, kReadV0}));
    // A complete write ends it; so does the P2.
    EXPECT_TRUE(reads_i({kReadV0, kInterpP1V0, kZeroV0, kReadV0}));
    EXPECT_TRUE(reads_i({kReadV0, kInterpP1V0, kInterpP2V0, kReadV0}));
}

TEST(PixelBarycentrics, TheInventorySuppliesOnlyWhatTheProgramReads) {
    using S = LaunchVgprState;
    const auto states = [](const Words& code, Offered offered, uint32_t fields) {
        const auto program = decode(code);
        std::vector<std::pair<S, bool>> out;
        for (const auto& word : pixel_launch_vgprs(mapping(fields, offered), false, &program))
            out.emplace_back(word.state, word.demanded);
        return out;
    };
    using States = std::vector<std::pair<S, bool>>;
    EXPECT_EQ(states({kReadV0}, Offered::PerPixel, kPerspCenter),
              (States{{S::Supplied, true}, {S::Unsupplied, false}}));
    EXPECT_EQ(states({kReadV0}, Offered::Unavailable, kPerspCenter),
              (States{{S::Unsupplied, true}, {S::Unsupplied, false}}));
    EXPECT_EQ(states({kInterpP1V0, kInterpP2V0}, Offered::PerPixel, kPerspCenter),
              (States{{S::Unsupplied, false}, {S::Unsupplied, false}}));
    // Two PERSP fields would name one BuiltIn twice: the first one read is bound.
    EXPECT_EQ(states({kReadV0, 0x7e0e0302u /* v_mov_b32 v7, v2 */}, Offered::PerPixel,
                     kPerspCenter | kPerspCentroid),
              (States{{S::Supplied, true},
                      {S::Unsupplied, false},
                      {S::Unsupplied, true},
                      {S::Unsupplied, false}}));
    // The SAMPLE fields need the device's sample-rate shading.
    EXPECT_EQ(states({kReadV0}, Offered::PerPixel, kPerspSample)[0].first, S::Unsupplied);
    EXPECT_EQ(states({kReadV0}, Offered::PerPixelAndSample, kPerspSample)[0].first, S::Supplied);
    // The pull-model triple belongs to the geometry route.
    EXPECT_EQ(states({kReadV0}, Offered::PerPixelAndSample, 1u << 3)[0].first, S::Unsupplied);
}

TEST(PixelBarycentrics, APredicateOverIIsAcceptedExactlyWhereTheDeviceSuppliesIt) {
    const auto refused = compile(compared(), mapping(kPerspCenter, Offered::Unavailable), 0x55191);
    EXPECT_TRUE(refused.empty());
    EXPECT_NE(last_terminal_reject_reason(0x55191).find("fabricated-fresh-mask-source"),
              std::string::npos);
    const auto accepted = compile(compared(), mapping(kPerspCenter, Offered::PerPixel), 0x55192);
    ASSERT_FALSE(accepted.empty()) << last_terminal_reject_reason(0x55192);
    EXPECT_EQ(barycentric_builtins(accepted), std::vector<uint32_t>{5286u});
    EXPECT_TRUE(declares_capability(accepted, kFragmentBarycentric));
    EXPECT_FALSE(declares_capability(accepted, kSampleRateShading));
    EXPECT_TRUE(spirv_reads_barycentrics(accepted));
}

// The program reads v0 only where it was just written. The emitted module still selects the old word
// in the other lanes, and v_readfirstlane carries that on, so without a value for it the program is
// refused.
TEST(PixelBarycentrics, AWordThatIsOnlyKeptIsBoundWhenTheProgramNeedsItToCompile) {
    Words code{0x7da2069fu /* v_cmpx_lt_u32 31, v3 */, kZeroV0, 0x7e0a0300u /* v_mov_b32 v5, v0 */,
               0x7e300505u /* v_readfirstlane_b32 s24, v5 */, 0x7e000218u /* v_mov_b32 v0, s24 */};
    const Words rest = compared();
    code.insert(code.end(), rest.begin(), rest.end());
    const auto program = decode(code);
    const InterpolationWordUse use(program);
    EXPECT_FALSE(use.reads_entry_word(0));
    EXPECT_TRUE(use.reads_entry_word(0, InterpolationWordUse::Kept));
    EXPECT_TRUE(compile(code, mapping(kPerspCenter, Offered::Unavailable), 0x55198).empty());
    const auto accepted = compile(code, mapping(kPerspCenter, Offered::PerPixel), 0x55199);
    ASSERT_FALSE(accepted.empty()) << last_terminal_reject_reason(0x55199);
    EXPECT_EQ(barycentric_builtins(accepted), std::vector<uint32_t>{5286u});
}

TEST(PixelBarycentrics, AProgramThatOnlyInterpolatesKeepsItsModule) {
    const Words code = exported({kInterpP1V0, kInterpP2V0}, 0, 0);
    const auto plain =
        compile(code, mapping(kPerspCenter | kPerspSample, Offered::Unavailable), 0x55193);
    ASSERT_FALSE(plain.empty());
    EXPECT_EQ(plain, compile(code, mapping(kPerspCenter | kPerspSample, Offered::PerPixelAndSample),
                             0x55194));
    EXPECT_FALSE(spirv_reads_barycentrics(plain));
}

TEST(PixelBarycentrics, EachFieldNamesItsOwnInterpolation) {
    const auto module = [](uint32_t field) {
        return compile(compared(), mapping(field, Offered::PerPixelAndSample), 0x55195);
    };
    const auto linear = module(kLinearCenter), centroid = module(kPerspCentroid);
    const auto sample = module(kPerspSample), linear_sample = module(kLinearSample);
    EXPECT_EQ(barycentric_builtins(linear), std::vector<uint32_t>{5287u});
    EXPECT_FALSE(decorates(linear, kSampleDecoration) || decorates(linear, kCentroidDecoration));
    EXPECT_EQ(barycentric_builtins(centroid), std::vector<uint32_t>{5286u});
    EXPECT_TRUE(decorates(centroid, kCentroidDecoration));
    EXPECT_FALSE(declares_capability(centroid, kSampleRateShading));
    EXPECT_EQ(barycentric_builtins(sample), std::vector<uint32_t>{5286u});
    EXPECT_TRUE(decorates(sample, kSampleDecoration));
    EXPECT_TRUE(declares_capability(sample, kSampleRateShading));
    EXPECT_EQ(barycentric_builtins(linear_sample), std::vector<uint32_t>{5287u});
    EXPECT_TRUE(decorates(linear_sample, kSampleDecoration));
}

TEST(PixelBarycentrics, SeveralDevicesOfferTheLeastOfThem) {
    reset_pixel_barycentrics_for_test();
    EXPECT_EQ(published_pixel_barycentrics(), Offered::Unavailable);
    publish_pixel_barycentrics(Offered::PerPixelAndSample);
    EXPECT_EQ(published_pixel_barycentrics(), Offered::PerPixelAndSample);
    publish_pixel_barycentrics(Offered::PerPixel);
    publish_pixel_barycentrics(Offered::PerPixelAndSample);
    EXPECT_EQ(published_pixel_barycentrics(), Offered::PerPixel);
    reset_pixel_barycentrics_for_test();
}

TEST(PixelBarycentrics, AProgramWithoutItsWordIsAnnouncedOnce) {
    EXPECT_FALSE(announce_unbound_barycentrics(0x55196, Offered::Unavailable, 0));
    EXPECT_TRUE(announce_unbound_barycentrics(0x55196, Offered::Unavailable, kPerspCenter));
    EXPECT_FALSE(announce_unbound_barycentrics(0x55196, Offered::Unavailable, kPerspCenter));
}
