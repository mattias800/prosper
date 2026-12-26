// An SCC branch on a lane mask in a pixel shader. Only one that leaves the program when no lane
// survives may be dropped; any other is the wave's branch, on an SCC that no lane has. Each program
// goes through the check against a 64-lane wave (tools/shader_fuzz).
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

namespace {
using namespace prosper::shader_fuzz;

struct Case {
    const char* name;
    const char* text;
};
class FragmentMaskBranches : public testing::TestWithParam<Case> {};

std::vector<uint32_t> dropped(const std::vector<uint32_t>& code) {
    auto pcs =
        prosper::gpu::mask_test_branches_for_test(code.data(), code.size(), /*wave32=*/false);
    std::ranges::sort(pcs);
    return pcs;
}
}   // namespace

TEST_P(FragmentMaskBranches, IsRefusedRatherThanDropped) {
    std::string error;
    const auto body = parse(GetParam().text, error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, Target::Pixel64);
    EXPECT_EQ(name(out.verdict), name(Verdict::Refused)) << out.detail;
    EXPECT_NE(out.detail.find("poisoned SCC at branch"), std::string::npos) << out.detail;
}

INSTANTIATE_TEST_SUITE_P(
    Programs, FragmentMaskBranches,
    testing::Values(Case{"taken_when_a_lane_is_set", "v_mov_b32_e32 v3, 0\n"
                                                     "v_cmp_ne_u32_e32 vcc, 42, v0\n"
                                                     "s_or_b64 vcc, 0, vcc\n"
                                                     "s_cbranch_scc1 L6\n"
                                                     "s_branch L7\n"
                                                     "L6:\n"
                                                     "v_add_nc_u32_e32 v3, 1, v3\n"
                                                     "L7:\n"},
                    Case{"scc1_skips_a_scalar", "s_mov_b32 s22, 5\n"
                                                "v_cmp_ne_u32_e32 vcc, 42, v0\n"
                                                "s_or_b64 vcc, 0, vcc\n"
                                                "s_cbranch_scc1 L6\n"
                                                "s_mov_b32 s22, 1\n"
                                                "L6:\n"
                                                "v_add_nc_u32_e32 v3, s22, v0\n"},
                    Case{"scc0_skips_a_scalar", "s_mov_b32 s22, 5\n"
                                                "v_cmp_gt_u32_e32 vcc, 0, v0\n"
                                                "s_and_b64 s[16:17], exec, vcc\n"
                                                "s_cbranch_scc0 L6\n"
                                                "s_mov_b32 s22, 1\n"
                                                "L6:\n"
                                                "v_add_nc_u32_e32 v3, s22, v0\n"}),
    [](const auto& test) { return std::string(test.param.name); });

TEST(FragmentMaskBranch, OnlyTheOneThatLeavesTheProgramIsDropped) {
    const auto program = [](uint32_t branch, uint32_t at_target) {
        return std::vector<uint32_t>{0x8a906a7e,   // s_andn2_b64 s[16:17], exec, vcc
                                     branch,
                                     0xbefe0410,   // s_mov_b64 exec, s[16:17]
                                     at_target,  0x00000000, 0xbf810000};
    };
    constexpr uint32_t scc0 = 0xbf840001, scc1 = 0xbf850001;
    constexpr uint32_t null_export = 0xf8001890, export_mrt0 = 0xf800180f;
    // An export of nothing still keeps the pixels of its EXEC, which the branch has not narrowed.
    EXPECT_EQ(dropped(program(scc0, null_export)), std::vector<uint32_t>{});
    EXPECT_EQ(dropped(program(scc0 + 2, null_export)), std::vector<uint32_t>{1}) << "s_endpgm";
    EXPECT_EQ(dropped(program(scc0 + 9, null_export)), std::vector<uint32_t>{}) << "unknown code";
    // Behind the first s_endpgm: another path that shows a colour, and one that shows nothing.
    auto two_ends = program(scc0 + 2, null_export);
    two_ends[1] = scc0 + 3;
    auto shows = two_ends, clears = two_ends;
    shows.insert(shows.end(), {export_mrt0, 0x00000000, 0xbf810000});
    clears.insert(clears.end(), {0xbefe0480, 0xf8001800, 0x00000000, 0xbf810000});
    EXPECT_EQ(dropped(shows), std::vector<uint32_t>{});
    EXPECT_EQ(dropped(clears), std::vector<uint32_t>{1});
    // Two tests that leave by the same end.
    std::vector<uint32_t> two_tests{0x8a906a7e, 0xbf840006,   // andn2 s[16:17], scc0
                                    0x8a906a10, 0xbf840004,   // andn2 s[16:17], s[16:17], vcc, scc0
                                    0xbefe0410, export_mrt0, 0x00000000, 0xbf810000,
                                    0xbefe0480, 0xf8001800,  0x00000000, 0xbf810000};
    EXPECT_EQ(dropped(two_tests), (std::vector<uint32_t>{1, 3}));
    EXPECT_EQ(dropped(program(scc1, null_export)), std::vector<uint32_t>{});
    EXPECT_EQ(dropped(program(scc0, export_mrt0)), std::vector<uint32_t>{});
}

// Leaving is not enough: every export that the branch skips has to discard the lanes of a wave in
// which the mask is empty.
TEST(FragmentMaskBranch, EveryExportItSkipsRunsUnderTheMask) {
    constexpr uint32_t test_mask = 0x87906a7e;   // s_and_b64 s[16:17], exec, vcc
    constexpr uint32_t narrow = 0xbefe0410;   // s_mov_b64 exec, s[16:17]
    constexpr uint32_t save = 0xbe94047e, restore = 0xbefe0414;   // s[20:21]
    constexpr uint32_t nop = 0xbf800000, end = 0xbf810000;
    const auto program = [](uint32_t first, uint32_t second, uint32_t third) {
        return std::vector<uint32_t>{test_mask, 0xbf840005, first,      second,
                                     third,     0xf800180f, 0x00000000, end};
    };
    EXPECT_EQ(dropped(program(narrow, nop, nop)), std::vector<uint32_t>{1});
    EXPECT_EQ(dropped(program(nop, nop, nop)), std::vector<uint32_t>{}) << "all lanes export";
    EXPECT_EQ(dropped(program(save, narrow, restore)), std::vector<uint32_t>{}) << "restored";
    EXPECT_EQ(dropped(program(narrow, save, restore)), std::vector<uint32_t>{1}) << "saved inside";
    // s_mov_b32 s17, 5 replaces half of the mask before it is used.
    EXPECT_EQ(dropped(program(0xbe910385, narrow, nop)), std::vector<uint32_t>{});
    // s_mov_b32 s15, 5 does not touch it.
    EXPECT_EQ(dropped(program(0xbe8f0385, narrow, nop)), std::vector<uint32_t>{1});
    // A branch around the narrowing (s_cbranch_vccz) leaves one way on which every lane exports.
    EXPECT_EQ(dropped(program(0xbf860001, narrow, nop)), std::vector<uint32_t>{});
}

// The Pathless needs the registers of its mask for other things and parks one half in a VGPR lane.
TEST(FragmentMaskBranch, HalfAMaskMayWaitInAVectorRegister) {
    const auto taken = [](const std::vector<std::vector<uint32_t>>& parts) {
        std::vector<uint32_t> words{0x87906a7e, 0};   // s_and_b64 s[16:17], exec, vcc; scc0
        for (const auto& part : parts) words.insert(words.end(), part.begin(), part.end());
        // s_mov_b64 exec, s[16:17]; the export
        words.insert(words.end(), {0xbefe0410, 0xf800180f, 0x00000000, 0xbf810000});
        words[1] = 0xbf840000u | static_cast<uint32_t>(words.size() - 3);   // to s_endpgm
        return dropped(words) == std::vector<uint32_t>{1};
    };
    const std::vector<uint32_t> save{0xd7610016, 0x00013c10};   // v_writelane_b32 v22, s16, 30
    const std::vector<uint32_t> reload{0xd7600010, 0x00013d16};   // v_readlane_b32 s16, v22, 30
    const std::vector<uint32_t> other_lane{0xd7600010, 0x00013b16};   // v_readlane_b32 s16, v22, 29
    const std::vector<uint32_t> reuse{0xbe900385};   // s_mov_b32 s16, 5
    const std::vector<uint32_t> overwrite{0x7e2c0280};   // v_mov_b32_e32 v22, 0
    EXPECT_TRUE(taken({save, reuse, reload}));
    EXPECT_FALSE(taken({save, reuse}));
    EXPECT_FALSE(taken({save, reuse, other_lane}));
    EXPECT_FALSE(taken({save, reuse, overwrite, reload}));
    EXPECT_FALSE(taken({reuse, save, reload}));
}

TEST(FragmentMaskBranch, ASaveexecThatTurnsLanesOnEndsTheProof) {
    // s_and_b64 s[16:17], exec, vcc; s_cbranch_scc0; s_mov_b64 exec, s[16:17]; ...; the export
    const auto taken = [](uint32_t then) {
        return dropped({0x87906a7e, 0xbf840004, 0xbefe0410, then, 0xf800180f, 0x00000000,
                        0xbf810000}) == std::vector<uint32_t>{1};
    };
    EXPECT_TRUE(taken(0xbe94246a));   // s_and_saveexec_b64 s[20:21], vcc
    EXPECT_FALSE(taken(0xbe94286a));   // s_orn2_saveexec_b64 s[20:21], vcc
    EXPECT_FALSE(taken(0xbe94296a));   // s_nand_saveexec_b64 s[20:21], vcc
}

// With 32 lanes VCC_HI is a mask of its own, and a compare into it says nothing about VCC_LO.
TEST(FragmentMaskBranch, ACompareIntoVccHiLeavesVccLoAlone) {
    const auto taken = [](uint32_t compared) {
        const std::vector<uint32_t> code{
            0x7d840080,   // v_cmp_eq_u32_e32 vcc_lo, 0, v0
            0x87106a7e,
            0xbf840006,   // s_and_b32 s16, exec_lo, vcc_lo; s_cbranch_scc0
            0xbefe0310,   // s_mov_b32 exec_lo, s16
            0xd4c20000u | compared,
            0x00020080,   // v_cmp_eq_u32_e64 <compared>, 0, v0
            0xbefe036a,   // s_mov_b32 exec_lo, vcc_lo
            0xf800180f,
            0x00000000,
            0xbf810000};
        const auto pcs =
            prosper::gpu::mask_test_branches_for_test(code.data(), code.size(), /*wave32=*/true);
        return pcs == std::vector<uint32_t>{2};
    };
    EXPECT_TRUE(taken(106));
    EXPECT_FALSE(taken(107));
}

// What a compiler schedules between the test and its branch.
TEST(FragmentMaskBranch, OnlyTheTestAndExecHaveToStandUntilTheBranch) {
    const auto taken = [](std::vector<uint32_t> between, uint32_t mask = 16) {
        std::vector<uint32_t> words{0x8a806a7e | mask << 16};   // s_andn2_b64 <mask>, exec, vcc
        words.insert(words.end(), between.begin(), between.end());
        const auto branch = static_cast<uint32_t>(words.size());
        const std::vector<uint32_t> rest{0xbf840003, 0xbefe0400 | mask,   // scc0; exec = mask
                                         0xf800180f, 0x00000000, 0xbf810000};
        words.insert(words.end(), rest.begin(), rest.end());
        return dropped(words) == std::vector<uint32_t>{branch};
    };
    EXPECT_TRUE(taken({}));
    EXPECT_TRUE(taken({0xf4080a0e, 0xfa000080, 0xf40c080e, 0xfa000000}));   // s_load_dwordx4, x8
    EXPECT_TRUE(taken({0x06060480}));   // v_add_f32_e32 v3, 0, v2
    EXPECT_TRUE(taken({0x7d840080}));   // v_cmp_eq_u32_e32 vcc, 0, v0, with the mask elsewhere
    EXPECT_FALSE(taken({0x7d840080}, 106)) << "the mask is VCC";
    EXPECT_FALSE(taken({0xf404040e, 0xfa000080})) << "s_load_dwordx2 s[16:17]";
    EXPECT_FALSE(taken({0x80148014})) << "s_add_u32 writes SCC";
    EXPECT_FALSE(taken({0x7da40080})) << "v_cmpx_eq_u32 writes EXEC";
    EXPECT_FALSE(taken({0x7e200502})) << "v_readfirstlane_b32 s16";
}

// One arm leaves a lane mask in s4 and the other a number. A structured if refuses to join the two,
// although nothing reads s4 before its next write; the dispatcher keeps each register by itself.
TEST(FragmentBranchRoute, TheDispatcherTakesWhatTheStructuredBodyRefuses) {
    const std::vector<uint32_t> code{
        0x7e000280, 0xbe800381, 0xbf068000,   // v0 = 0; s0 = 1; s_cmp_eq_u32 s0, 0
        0xbf840004,   // s_cbranch_scc0: the number
        0x7d840080, 0xbe84036a, 0xbf800000,   // v_cmp_eq_u32 vcc_lo, 0, v0; s_mov_b32 s4, vcc_lo
        0xbf820001, 0xbe840385,   // s_branch; s_mov_b32 s4, 5
        0xbe84037e, 0xd5010001, 0x0011e480,   // s_mov_b32 s4, exec_lo; v_cndmask_b32 v1, 0, 1.0, s4
        0x7e040280, 0xbf840001, 0x7e0602f2,   // v2 = 0; s_cbranch_scc0; v3 = 1.0
        0xf800180f, 0x01010101, 0xbf810000};
    EXPECT_FALSE(
        prosper::gpu::recompile_fragment_wave32_for_test(code.data(), code.size()).empty());
}
