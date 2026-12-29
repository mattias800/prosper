// A branch on VCC or EXEC before a counted loop is the wave's: every lane takes the arm one lane
// chose. A loop that never writes EXEC runs for the lanes that entered it. Each program is compared with the model of a 64-lane wave (tools/shader_fuzz).
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {
using namespace prosper::shader_fuzz;

struct Case {
    const char* name;
    const char* text;
};
class CountedLoopPrelude : public testing::TestWithParam<Case> {};
}   // namespace

TEST_P(CountedLoopPrelude, EveryLaneTakesTheArmTheWaveChose) {
    std::string error;
    const auto body = parse(GetParam().text, error);
    if (!body) FAIL() << error;
    for (Target target : kWave64Targets) {
        const Outcome out = Harness{}.run(*body, target);
        EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << name(target) << ": " << out.detail;
    }
}

INSTANTIATE_TEST_SUITE_P(
    Programs, CountedLoopPrelude,
    testing::Values(Case{"entered_by_some_lanes", "v_mov_b32_e32 v3, 5\n"
                                                  "v_cmpx_gt_u32_e32 40, v0\n"
                                                  "s_mov_b32 s20, 0\n"
                                                  "L2:\n"
                                                  "s_add_u32 s20, s20, 1\n"
                                                  "v_add_nc_u32_e32 v3, v3, v0\n"
                                                  "s_cmp_lt_u32 s20, 6\n"
                                                  "s_cbranch_scc1 L2\n"
                                                  "v_add_nc_u32_e32 v3, 1, v3\n"
                                                  "s_mov_b64 exec, -1\n"},
                    Case{"skipped_by_an_empty_exec", "s_mov_b32 s22, 5\n"
                                                     "s_nand_saveexec_b64 s[40:41], 1\n"
                                                     "s_cbranch_execz L0\n"
                                                     "s_mov_b32 s22, 1\n"
                                                     "L0:\n"
                                                     "s_mov_b64 exec, s[40:41]\n"
                                                     "s_mov_b32 s30, 0\n"
                                                     "L2:\n"
                                                     "s_add_i32 s30, s30, 1\n"
                                                     "s_cmp_lt_u32 s30, 2\n"
                                                     "s_cbranch_scc1 L2\n"
                                                     "v_mov_b32_e32 v3, s22\n"},
                    Case{"skipped_by_an_empty_vcc", "s_mov_b32 s22, 5\n"
                                                    "v_cmp_eq_u32_e32 vcc, 41, v0\n"
                                                    "s_cbranch_vccz L0\n"
                                                    "s_mov_b32 s22, 1\n"
                                                    "L0:\n"
                                                    "s_mov_b32 s30, 0\n"
                                                    "L2:\n"
                                                    "s_add_i32 s30, s30, 1\n"
                                                    "s_cmp_lt_u32 s30, 2\n"
                                                    "s_cbranch_scc1 L2\n"
                                                    "v_mov_b32_e32 v3, s22\n"},
                    Case{"skipped_by_a_lane_of_vcc", "s_mov_b32 s22, 5\n"
                                                     "v_cmp_eq_u32_e32 vcc, 41, v0\n"
                                                     "s_cbranch_vccnz L0\n"
                                                     "s_mov_b32 s22, 1\n"
                                                     "L0:\n"
                                                     "s_mov_b32 s30, 0\n"
                                                     "L2:\n"
                                                     "s_add_i32 s30, s30, 1\n"
                                                     "s_cmp_lt_u32 s30, 2\n"
                                                     "s_cbranch_scc1 L2\n"
                                                     "v_mov_b32_e32 v3, s22\n"},
                    Case{"two_arms", "s_mov_b32 s22, 5\n"
                                     "v_cmp_eq_u32_e32 vcc, 41, v0\n"
                                     "s_cbranch_vccz L0\n"
                                     "s_mov_b32 s22, 1\n"
                                     "s_branch L1\n"
                                     "L0:\n"
                                     "s_mov_b32 s22, 2\n"
                                     "L1:\n"
                                     "s_mov_b32 s30, 0\n"
                                     "L2:\n"
                                     "s_add_i32 s30, s30, 1\n"
                                     "s_cmp_lt_u32 s30, 2\n"
                                     "s_cbranch_scc1 L2\n"
                                     "v_mov_b32_e32 v3, s22\n"}),
    [](const auto& test) { return std::string(test.param.name); });
