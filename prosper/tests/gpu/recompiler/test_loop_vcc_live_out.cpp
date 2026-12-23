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
    ASSERT_TRUE(body) << error;
    const Outcome portable = Harness{}.run(*body, Target::Compute0);
    EXPECT_EQ(name(portable.verdict), name(Verdict::Refused)) << portable.detail;
    EXPECT_NE(portable.detail.find("s106 is live"), std::string::npos) << portable.detail;
    const Outcome native = Harness{}.run(*body, Target::Compute64);
    EXPECT_EQ(name(native.verdict), name(Verdict::Pass)) << native.detail;
}

INSTANTIATE_TEST_SUITE_P(Compares, LoopVccLiveOut,
                         testing::Values("v_cmp_gt_u32_e32", "v_cmp_gt_u32_e64"),
                         [](const auto& test) { return std::string(test.param + 13); });
