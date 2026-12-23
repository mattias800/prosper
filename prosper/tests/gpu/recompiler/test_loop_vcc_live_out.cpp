// VCC read after a compute loop that lanes leave one by one. A later pass still writes 0 for a lane that
// left, so only a route that keeps the whole wave has the right mask. Each program is compared with the
// model of a 64-lane wave (tools/shader_fuzz).
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {
using namespace prosper::shader_fuzz;

class LoopVccLiveOut : public testing::TestWithParam<const char*> {};
}   // namespace

// The compact compare and the long one that names VCC as its destination.
TEST_P(LoopVccLiveOut, NeedsTheWholeWave) {
    const std::string text = std::string("v_mov_b32_e32 v3, 0\n"
                                         "v_mov_b32_e32 v1, 1\n"
                                         "s_mov_b64 s[40:41], exec\n"
                                         "s_mov_b32 s30, 0\n"
                                         "L1:\n"
                                         "s_add_i32 s30, s30, 23\n") +
                             GetParam() +
                             " vcc, s30, v0\n"
                             "v_cmpx_lt_u32_e32 s30, v0\n"
                             "s_cbranch_execnz L1\n"
                             "s_mov_b64 exec, s[40:41]\n"
                             "v_cndmask_b32_e32 v3, 0, v1, vcc\n";
    std::string error;
    const auto body = parse(text, error);
    if (!body) FAIL() << error;
    for (const Target target : {Target::Compute0, Target::Compute64}) {
        const Outcome out = Harness{}.run(*body, target);
        EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << name(target) << ": " << out.detail;
    }
}

INSTANTIATE_TEST_SUITE_P(Compares, LoopVccLiveOut,
                         testing::Values("v_cmp_gt_u32_e32", "v_cmp_gt_u32_e64"),
                         [](const auto& test) { return std::string(test.param + 13); });

// A VCC branch inside such a loop votes with the bits of the lanes that have left as well: here lane 0
// leaves first and is the only one set.
TEST(LoopVccBranch, CountsTheLanesThatLeft) {
    std::string error;
    const auto body = parse("v_mov_b32_e32 v3, 0\n"
                            "s_mov_b32 s30, 0\n"
                            "L0:\n"
                            "s_mov_b64 vcc, 1\n"
                            "s_cbranch_vccz L4\n"
                            "v_xor_b32_e32 v3, 1, v3\n"
                            "L4:\n"
                            "s_add_i32 s30, s30, 19\n"
                            "v_cmpx_lt_u32_e32 s30, v0\n"
                            "s_cbranch_execnz L0\n",
                            error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, Target::Compute64);
    EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << out.detail;
}

// The OR of two masks of this pass holds no lane that has left, so the loop needs no such lane's vote.
// It keeps its form: a dispatcher would end each case with a switch.
TEST(LoopVccBranch, TheOrOfTwoMasksOfThisPassNeedsNoOtherLane) {
    std::string error;
    const auto body = parse("v_mov_b32_e32 v3, 0\n"
                            "s_mov_b32 s30, 0\n"
                            "L0:\n"
                            "v_cmp_gt_u32_e64 s[14:15], 9, v0\n"
                            "s_cmp_eq_u32 s30, 38\n"
                            "s_cselect_b64 vcc, exec, 0\n"
                            "s_or_b64 vcc, vcc, s[14:15]\n"
                            "s_cbranch_vccz L4\n"
                            "v_xor_b32_e32 v3, 1, v3\n"
                            "L4:\n"
                            "s_add_i32 s30, s30, 19\n"
                            "v_cmpx_lt_u32_e32 s30, v0\n"
                            "s_cbranch_execnz L0\n",
                            error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, Target::Compute64);
    EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << out.detail;
}
