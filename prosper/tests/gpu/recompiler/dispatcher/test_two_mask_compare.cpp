// V_CMP_EQ_U64 and V_CMP_NE_U64 of two lane masks in compute, which ask whether any lane differs
// (Ninja Gaiden 4 makes a mask from a yes or no and compares it with EXEC), and S_LSHR_B64 into EXEC,
// which leaves that many lanes. Each program is compared with the model of a 64-lane wave.
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>
#include <tuple>

namespace {
using namespace prosper::shader_fuzz;

struct Case {
    const char* name;
    const char* text;
};
// s20 is 5. Lanes 0..9 are in s[14:15], and in s[16:17] as well.
constexpr const char* kStart = "v_mov_b32_e32 v3, 3\n"
                               "s_mov_b32 s20, 5\n"
                               "v_cmp_gt_u32_e64 s[14:15], 10, v0\n"
                               "v_cmp_gt_u32_e64 s[16:17], 10, v0\n";
// A loop with two ways out makes the program one for the dispatcher.
constexpr const char* kLoop = "s_mov_b32 s21, 0\n"
                              "top:\n"
                              "s_add_u32 s21, s21, 1\n"
                              "s_cmp_lt_u32 s21, 3\n"
                              "s_cbranch_scc0 out\n"
                              "s_cmp_eq_u32 s21, 2\n"
                              "s_cbranch_scc1 out\n"
                              "s_branch top\n"
                              "out:\n";
constexpr const char* kUse = "v_cndmask_b32_e64 v3, v3, v0, s[18:19]\n";

constexpr Case kCases[] = {
    {"AYesIsExec", "s_cmp_eq_u32 s20, 5\n"
                   "s_cselect_b64 vcc, exec, 0\n"
                   "v_cmp_ne_u64_e64 s[18:19], vcc, exec\n"},
    {"ANoIsNotExec", "s_cmp_eq_u32 s20, 6\n"
                     "s_cselect_b64 vcc, exec, 0\n"
                     "v_cmp_ne_u64_e64 s[18:19], vcc, exec\n"},
    {"EqualMasks", "v_cmp_eq_u64_e64 s[18:19], s[14:15], s[16:17]\n"},
    {"OneLaneDiffers", "v_cmp_gt_u32_e64 s[16:17], 11, v0\n"
                       "v_cmp_ne_u64_e64 s[18:19], s[14:15], s[16:17]\n"},
    {"OnlyTheLanesThatRunGetTheAnswer", "v_cmp_gt_u32_e64 s[16:17], 11, v0\n"
                                        "s_mov_b64 s[22:23], exec\n"
                                        "v_cmpx_lt_u32_e32 20, v0\n"
                                        "v_cmp_ne_u64_e64 s[18:19], s[14:15], s[16:17]\n"
                                        "s_mov_b64 exec, s[22:23]\n"},
    {"IntoVcc", "v_cmp_eq_u64_e64 vcc, s[14:15], s[16:17]\n"
                "s_mov_b64 s[18:19], vcc\n"},
    {"ExecOfTheFirstLanes", "s_mov_b64 s[22:23], exec\n"
                            "s_lshr_b64 exec, -1, s20\n"
                            "v_mov_b32_e32 v3, 9\n"
                            "s_mov_b64 exec, s[22:23]\n"
                            "s_mov_b64 s[18:19], s[14:15]\n"},
};

class TwoMasks : public testing::TestWithParam<std::tuple<bool, Case>> {};

TEST_P(TwoMasks, AgreeWithTheWave) {
    const auto& [loop, test] = GetParam();
    std::string error;
    const auto body = parse(std::string(kStart) + (loop ? kLoop : "") + test.text + kUse, error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, Target::Compute64);
    EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << out.detail;
}

// A wave that the launch does not fill is not all ones, and its missing lanes cannot say so.
TEST(TwoMasksInCompute, DoNotAnswerForAConstantOfOnes) {
    std::string error;
    const auto body =
        parse(std::string(kStart) + "v_cmp_eq_u64_e64 s[18:19], exec, -1\n" + kUse, error);
    if (!body) FAIL() << error;
    EXPECT_EQ(name(Harness{}.run(*body, Target::Compute64).verdict), name(Verdict::Refused));
}

INSTANTIATE_TEST_SUITE_P(Programs, TwoMasks,
                         testing::Combine(testing::Bool(), testing::ValuesIn(kCases)),
                         [](const auto& test) {
                             return std::string(std::get<1>(test.param).name) +
                                    (std::get<0>(test.param) ? "InTheDispatcher" : "");
                         });
}   // namespace
