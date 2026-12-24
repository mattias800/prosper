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
