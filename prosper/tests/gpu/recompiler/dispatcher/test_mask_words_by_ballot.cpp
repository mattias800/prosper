// The last retry of a compute program (mask_gives_words): a wave mask gives its two dwords by ballot
// wherever they are wanted. Each program is compared with the model of a 64-lane wave
// (tools/shader_fuzz), which also runs its random programs through this retry (compute-ballot64).
#include "fixtures/arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {
using namespace prosper::shader_fuzz;

struct Case {
    const char* name;
    const char* text;
};

// Lanes 0..9 are in s[14:15], lanes 0..39 in s[16:17].
constexpr const char* kSetup = "v_mov_b32_e32 v3, 0\n"
                               "s_mov_b32 s20, 5\n"
                               "s_mov_b32 s21, 7\n"
                               "v_cmp_gt_u32_e64 s[14:15], 10, v0\n"
                               "v_cmp_gt_u32_e64 s[16:17], 40, v0\n"
                               "s_cmp_lt_u32 s20, s21\n";

constexpr Case kCases[] = {
    // One way leaves a mask, the other two dwords; behind the join it is read both ways.
    {"MaskOnOneWayDwordsOnTheOther", "s_cbranch_scc1 L0\n"
                                     "s_mov_b32 s14, 3\n"
                                     "s_mov_b32 s15, 1\n"
                                     "L0:\n"
                                     "v_cndmask_b32_e64 v3, v3, v0, s[14:15]\n"
                                     "v_xor_b32_e32 v3, s15, v3\n"
                                     "v_xor_b32_e32 v3, s14, v3\n"},
    {"DwordsOnTheWayTaken", "s_cbranch_scc0 L0\n"
                            "s_mov_b32 s14, 3\n"
                            "s_mov_b32 s15, 1\n"
                            "L0:\n"
                            "v_cndmask_b32_e64 v3, v3, v0, s[14:15]\n"
                            "v_xor_b32_e32 v3, s14, v3\n"},
    // One half is overwritten on one way: the other half is still the mask's.
    {"HalfOverwrittenOnOneWay", "s_cbranch_scc0 L0\n"
                                "s_mov_b32 s16, 3\n"
                                "L0:\n"
                                "v_xor_b32_e32 v3, s17, v3\n"
                                "v_cndmask_b32_e64 v3, v3, v0, s[16:17]\n"},
    // A compare of one half decides SCC, which selects a mask.
    {"HalfDecidesAMask", "s_mov_b64 vcc, s[16:17]\n"
                         "s_and_b32 vcc_lo, s20, 4\n"
                         "s_cbranch_scc0 L0\n"
                         "s_cmp_lg_u32 vcc_lo, 0\n"
                         "s_cselect_b64 vcc, exec, 0\n"
                         "v_cndmask_b32_e32 v3, v3, v0, vcc\n"
                         "L0:\n"},
    // Two numbers, one in each half, are read behind the branch as numbers and as the mask they make.
    {"TwoNumbersInVcc", "s_and_b32 vcc_lo, s20, 4\n"
                        "s_and_b32 vcc_hi, s21, 3\n"
                        "s_cbranch_scc0 L0\n"
                        "v_cndmask_b32_e32 v3, v3, v0, vcc\n"
                        "v_xor_b32_e32 v3, vcc_lo, v3\n"
                        "v_xor_b32_e32 v3, vcc_hi, v3\n"
                        "L0:\n"},
    // The numbers have bits of lanes that do not run, which the mask form drops.
    {"TwoNumbersInVccUnderPartOfTheLanes", "s_mov_b64 s[18:19], exec\n"
                                           "s_mov_b64 exec, s[14:15]\n"
                                           "s_or_b32 vcc_lo, s20, 0x10000\n"
                                           "s_or_b32 vcc_hi, s21, 0x40\n"
                                           "s_cbranch_scc0 L0\n"
                                           "v_xor_b32_e32 v3, vcc_lo, v3\n"
                                           "v_xor_b32_e32 v3, vcc_hi, v3\n"
                                           "L0:\n"
                                           "v_add_nc_u32_e32 v3, vcc_lo, v3\n"
                                           "s_mov_b64 exec, s[18:19]\n"},
    // Both halves go through lanes of a vector register, and meet a dword there.
    {"HalvesThroughLanes", "v_mov_b32_e32 v4, 0\n"
                           "v_writelane_b32 v4, s16, 3\n"
                           "s_cbranch_scc0 L0\n"
                           "v_writelane_b32 v4, s20, 3\n"
                           "L0:\n"
                           "v_writelane_b32 v4, s17, 4\n"
                           "v_readlane_b32 s14, v4, 3\n"
                           "v_readlane_b32 s15, v4, 4\n"
                           "v_cndmask_b32_e64 v3, v3, v0, s[14:15]\n"
                           "v_xor_b32_e32 v3, s15, v3\n"},
    // The same through VCC, which restores EXEC behind a branch.
    {"ExecFromVccDwords", "v_mov_b32_e32 v4, 0\n"
                          "v_writelane_b32 v4, s16, 3\n"
                          "v_writelane_b32 v4, s17, 4\n"
                          "v_readlane_b32 s14, v4, 3\n"
                          "v_readlane_b32 s15, v4, 4\n"
                          "s_mov_b64 vcc, s[14:15]\n"
                          "s_mov_b64 s[18:19], exec\n"
                          "s_cbranch_scc0 L0\n"
                          "v_mov_b32_e32 v3, 9\n"
                          "L0:\n"
                          "s_mov_b64 exec, vcc\n"
                          "v_add_nc_u32_e32 v3, v0, v3\n"
                          "s_mov_b64 exec, s[18:19]\n"},
    // 007 First Light inverts a mask whose halves came back from their lanes one by one.
    {"InvertedAfterItsHalvesComeBack", "v_mov_b32_e32 v4, 0\n"
                                       "v_writelane_b32 v4, s16, 3\n"
                                       "s_cbranch_scc0 L0\n"
                                       "v_writelane_b32 v4, s20, 3\n"
                                       "L0:\n"
                                       "v_writelane_b32 v4, s17, 4\n"
                                       "v_readlane_b32 s15, v4, 4\n"
                                       "v_readlane_b32 s14, v4, 3\n"
                                       "s_not_b64 vcc, s[14:15]\n"
                                       "v_cndmask_b32_e32 v3, v3, v0, vcc\n"},
    // A read puts the other form of a pair beside the one it has. The next block takes that form, which
    // no case has stored yet.
    {"MaskFormReadBeforeAJoin", "s_cbranch_scc0 L0\n"
                                "s_mov_b32 s14, 3\n"
                                "s_mov_b32 s15, 1\n"
                                "s_cbranch_scc0 L1\n"
                                "v_cndmask_b32_e64 v3, v3, v0, s[14:15]\n"
                                "L0:\n"
                                "v_cndmask_b32_e64 v3, 1, 2, s[14:15]\n"
                                "s_mov_b32 s14, 3\n"
                                "s_mov_b32 s15, 1\n"
                                "L1:\n"},
    {"HalfOfVccReadBeforeAJoin", "s_mov_b32 vcc_lo, 9\n"
                                 "s_mov_b32 vcc_hi, 9\n"
                                 "s_cbranch_scc0 L0\n"
                                 "v_cmp_gt_u32_e32 vcc, 40, v0\n"
                                 "s_mov_b32 vcc_hi, 3\n"
                                 "s_cbranch_scc0 L1\n"
                                 "v_xor_b32_e32 v3, vcc_lo, v3\n"
                                 "L0:\n"
                                 "v_xor_b32_e32 v3, vcc_lo, v3\n"
                                 "v_add_nc_u32_e32 v3, vcc_hi, v3\n"
                                 "v_add_nc_u32_e32 v3, vcc_lo, v3\n"
                                 "L1:\n"},
    // The half a path keeps from a mask meets a dword.
    {"KeptHalfMeetsADword", "s_cbranch_scc0 L0\n"
                            "s_mov_b32 s14, s20\n"
                            "s_cbranch_scc0 L0\n"
                            "s_mov_b32 s15, s21\n"
                            "L0:\n"
                            "v_xor_b32_e32 v3, s15, v3\n"
                            "v_xor_b32_e32 v3, s14, v3\n"},
    // The mask changes in a loop, and its half counts the passes.
    {"HalfReadInALoop", "s_mov_b32 s30, 0\n"
                        "L0:\n"
                        "s_and_b64 s[14:15], s[14:15], s[16:17]\n"
                        "s_add_i32 s30, s30, s14\n"
                        "s_lshr_b64 s[14:15], s[14:15], 3\n"
                        "s_cmp_lg_u32 s14, 0\n"
                        "s_cbranch_scc1 L0\n"
                        "v_mov_b32_e32 v3, s30\n"},
    // A waterfall of RE Engine counts the lanes of VCC, which held a number before.
    {"CountsOfAMaskBesideItsWords", "s_mov_b64 s[22:23], 0\n"
                                    "s_cbranch_scc0 L0\n"
                                    "v_readfirstlane_b32 vcc_lo, v0\n"
                                    "v_cmp_gt_u32_e32 vcc, 40, v0\n"
                                    "s_bcnt1_i32_b64 s20, vcc\n"
                                    "s_ff1_i32_b64 s21, vcc\n"
                                    "v_xor_b32_e32 v3, vcc_lo, v3\n"
                                    "v_cmp_lt_u32_e64 s[14:15], 35, v0\n"
                                    "s_bcnt1_i32_b64 s22, s[14:15]\n"
                                    "s_ff1_i32_b64 s23, s[14:15]\n"
                                    "v_xor_b32_e32 v3, s15, v3\n"
                                    "L0:\n"
                                    "v_add_nc_u32_e32 v3, s20, v3\n"
                                    "v_add_nc_u32_e32 v3, s21, v3\n"
                                    "v_add_nc_u32_e32 v3, s22, v3\n"
                                    "v_add_nc_u32_e32 v3, s23, v3\n"},
    {"CountOfVccFromTwoNumbers", "s_mov_b32 vcc_lo, 9\n"
                                 "s_mov_b32 vcc_hi, 7\n"
                                 "s_cbranch_scc0 L0\n"
                                 "s_bcnt1_i32_b64 vcc_lo, vcc\n"
                                 "v_xor_b32_e32 v3, vcc_lo, v3\n"
                                 "L0:\n"},
    // v1 is loaded under a narrowed EXEC, so what s_cselect chooses by is a word some lane may never
    // have had. The choice is still a lane mask: a branch, and a spill of one half, need it whole.
    {"MaskChosenByAnUnloadedWordIsBranchedOn", "s_mov_b32 s30, 0\n"
                                               "s_mov_b32 s21, 3\n"
                                               "v_mov_b32_e32 v5, 0\n"
                                               "s_cmp_eq_u32 s21, 0\n"
                                               "s_cbranch_scc0 L5\n"
                                               "s_branch L6\n"
                                               "L1:\n"
                                               "L5:\n"
                                               "v_xor_b32_e32 v6, 0x55, v0\n"
                                               "v_cmpx_ne_u32_e32 3, v6\n"
                                               "v_add_nc_u32_e32 v1, 4, v0\n"
                                               "s_mov_b64 exec, -1\n"
                                               "v_readfirstlane_b32 s20, v1\n"
                                               "s_cmp_lt_u32 s21, s20\n"
                                               "s_cselect_b64 s[14:15], exec, 0\n"
                                               "v_cmp_gt_u32_e32 vcc, 9, v0\n"
                                               "s_cbranch_vccz L6\n"
                                               "s_mov_b64 vcc, s[14:15]\n"
                                               "s_cbranch_vccz L6\n"
                                               "v_add_nc_u32_e32 v3, 5, v3\n"
                                               "L6:\n"
                                               "s_add_i32 s30, s30, 1\n"
                                               "s_cmp_lt_u32 s30, 3\n"
                                               "s_cbranch_scc1 L1\n"},
    {"HalfOfThatMaskComesBackFromASpill", "s_mov_b32 s30, 0\n"
                                          "s_mov_b32 s21, 3\n"
                                          "v_mov_b32_e32 v5, 0\n"
                                          "s_cmp_eq_u32 s21, 0\n"
                                          "s_cbranch_scc0 L5\n"
                                          "s_branch L6\n"
                                          "L1:\n"
                                          "L5:\n"
                                          "v_xor_b32_e32 v6, 0x55, v0\n"
                                          "v_cmpx_ne_u32_e32 3, v6\n"
                                          "v_add_nc_u32_e32 v1, 4, v0\n"
                                          "s_mov_b64 exec, -1\n"
                                          "v_readfirstlane_b32 s20, v1\n"
                                          "s_cmp_lt_u32 s21, s20\n"
                                          "s_cselect_b64 s[14:15], exec, 0\n"
                                          "v_cmp_gt_u32_e32 vcc, 9, v0\n"
                                          "v_writelane_b32 v5, s14, 2\n"
                                          "s_mov_b32 s14, 7\n"
                                          "s_cbranch_vccz L6\n"
                                          "v_add_nc_u32_e32 v3, s14, v3\n"
                                          "v_readlane_b32 s14, v5, 2\n"
                                          "s_and_b64 vcc, exec, s[14:15]\n"
                                          "s_cbranch_vccz L6\n"
                                          "v_add_nc_u32_e32 v3, 1, v3\n"
                                          "L6:\n"
                                          "s_add_i32 s30, s30, 1\n"
                                          "s_cmp_lt_u32 s30, 3\n"
                                          "s_cbranch_scc1 L1\n"},
};

class MaskWordsByBallot : public testing::TestWithParam<Case> {};
}   // namespace

TEST_P(MaskWordsByBallot, AgreesWithTheWave) {
    std::string error;
    const auto body = parse(std::string(kSetup) + GetParam().text, error);
    if (!body) FAIL() << error;
    for (const Target target : {Target::Ballot64, Target::Compute64}) {
        const Outcome out = Harness{}.run(*body, target);
        EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << name(target) << ": " << out.detail;
    }
}

INSTANTIATE_TEST_SUITE_P(Programs, MaskWordsByBallot, testing::ValuesIn(kCases),
                         [](const auto& test) { return std::string(test.param.name); });

// A wave that the launch does not fill has lanes without an invocation: a ballot cannot give their
// bits, so the retry leaves such a program refused.
TEST(MaskWordsByBallotLaunch, NeedsWavesTheLaunchFills) {
    std::string error;
    const auto body = parse(std::string(kSetup) + kCases[0].text, error);
    if (!body) FAIL() << error;
    auto code = encode(with_frame(*body, Target::Ballot64));
    if (!code) FAIL() << "a branch has no label";
    code->push_back(0xbf810000u);   // s_endpgm
    auto config = prosper::test::arbitrary_placeholder::config();
    config.native_subgroup_size = 64;
    config.only_mask_words_by_ballot = true;
    auto resources = prosper::test::arbitrary_placeholder::table();
    resources.resources.at(0).size = kSlots * 64 * 4;
    const auto compiles = [&] {
        return !prosper::gpu::recompile_compute(code->data(), code->size(), &resources, config)
                    .empty();
    };
    EXPECT_TRUE(compiles());
    config.exact_thread_extent = true;
    config.threads_x = 100;
    config.threads_y = config.threads_z = 1;
    EXPECT_FALSE(compiles());
}

// A pixel shader knows only the lanes that run, so a rule for its words shows here and not above.
namespace {
std::string refusal_of_pixels(const char* text) {
    std::string error;
    const auto body = parse(text, error);
    if (!body) return error;
    const auto words = encode(*body);
    if (!words) return "a branch has no label";
    // v_interp_mov_f32 v5 and v9, attribute 0; s_buffer_load_dword s30, s[8:11], 0
    std::vector<uint32_t> code{0xc8160002u, 0xc8260002u, 0xf4200784u, 0xfa000000u};
    code.insert(code.end(), words->begin(), words->end());
    code.insert(code.end(), {0xf800180fu, 0x01010101u, 0xbf810000u});   // exp mrt0 v1; s_endpgm
    static uint64_t program = 0x57990000u;
    prosper::gpu::FragmentInterpolationLayout layout;
    layout.attribute_mask = layout.passthrough_mask = 1;
    prosper::gpu::ShaderResource numbers;
    numbers.cls = prosper::gpu::ResourceClass::ConstantBuffer;
    numbers.sgpr_base = 8;
    numbers.binding = 0;
    numbers.stride = 16;
    numbers.size = 256;
    prosper::gpu::ShaderResourceTable resources;
    resources.resources.push_back(numbers);
    const auto module = prosper::gpu::recompile_fragment(
        code.data(), code.size(), &resources, nullptr, UINT32_MAX, &layout, false,
        {prosper::gpu::RecompileDiagnosticStage::Fragment, ++program});
    return module.empty() ? "refused: " + prosper::gpu::last_terminal_reject_reason(program) : "";
}

// Two ways into a loop, which only the dispatcher takes.
constexpr const char* kTwoWaysIn = "v_mov_b32_e32 v1, 0\n"
                                   "v_readfirstlane_b32 s1, v5\n"
                                   "s_cmp_lg_u32 s1, 0\n"
                                   "s_cbranch_scc0 L8\n"
                                   "L7:\n"
                                   "s_add_i32 s1, s1, 1\n"
                                   "L8:\n"
                                   "s_add_i32 s1, s1, 2\n"
                                   "s_cmp_lt_u32 s1, 9\n"
                                   "s_cbranch_scc1 L7\n";
}   // namespace

// Ninja Gaiden 4 spills to the register that held an interpolated input, behind one test, and reloads
// behind another.
TEST(MaskWordsOfPixels, AWayAroundTheSpillFindsTheInterpolatedInput) {
    EXPECT_EQ(refusal_of_pixels((std::string(kTwoWaysIn) + "s_cmp_lg_u32 s1, 10\n"
                                                           "s_cbranch_scc0 L0\n"
                                                           "v_writelane_b32 v9, s1, 3\n"
                                                           "L0:\n"
                                                           "s_cmp_lg_u32 s1, 11\n"
                                                           "s_cbranch_scc0 L1\n"
                                                           "v_readlane_b32 s12, v9, 3\n"
                                                           "v_mov_b32_e32 v1, s12\n"
                                                           "L1:\n")
                                    .c_str()),
              "");
}

// The halves of a compare's mask send the program to the last retry, where two loaded numbers meet in
// VCC: a pixel shader does not know which lanes such a pattern stands for.
TEST(MaskWordsOfPixels, TwoLoadedNumbersInVccStayNumbers) {
    EXPECT_EQ(refusal_of_pixels((std::string(kTwoWaysIn) + "v_cmp_gt_u32_e64 s[14:15], 10, v5\n"
                                                           "s_mov_b32 vcc_hi, 7\n"
                                                           "s_mov_b32 vcc_lo, s1\n"
                                                           "s_cmp_lg_u32 s1, 10\n"
                                                           "s_cbranch_scc0 L0\n"
                                                           "s_add_i32 vcc_lo, s30, 0x50\n"
                                                           "s_and_b32 vcc_hi, vcc_lo, -3\n"
                                                           "L0:\n"
                                                           "v_mov_b32_e32 v1, vcc_lo\n"
                                                           "v_xor_b32_e32 v1, vcc_hi, v1\n"
                                                           "v_xor_b32_e32 v1, s15, v1\n")
                                    .c_str()),
              "");
}
