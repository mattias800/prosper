// A 32-bit logical operation of two numbers may leave its result in a half of VCC. Its SCC is then
// "result != 0" in every stage, and a branch in a program with a loop may use it.
// Each program is compared with the model of a 64-lane wave (tools/shader_fuzz).
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {
using namespace prosper::shader_fuzz;

// The loop with two ways out makes this a program for the dispatcher.
constexpr const char* kLoop = "s_mov_b32 s20, 0\n"
                              "s_mov_b32 s22, 1\n"
                              "s_and_b32 s21, s23, 0xff\n"
                              "top:\n"
                              "s_add_u32 s20, s20, 1\n"
                              "s_cmp_lt_u32 s20, 3\n"
                              "s_cbranch_scc0 out\n"
                              "s_cmp_eq_u32 s20, 2\n"
                              "s_cbranch_scc1 out\n"
                              "s_branch top\n"
                              "out:\n";
constexpr const char* kBranch = "s_cbranch_scc0 skip\n"
                                "s_mov_b32 s22, 9\n"
                                "skip:\n"
                                "v_mov_b32_e32 v3, s22\n";

Outcome run(const std::string& text, Target target) {
    std::string error;
    const auto body = parse(text, error);
    EXPECT_TRUE(body) << error;
    return body ? Harness{}.run(*body, target) : Outcome{.verdict = Verdict::Broken};
}

class VccNumberScc : public testing::TestWithParam<Target> {};

TEST_P(VccNumberScc, DecidesABranch) {
    for (const char* setup : {"s_mov_b32 vcc_hi, 6\n", "s_mov_b32 vcc_hi, 1\n"})
        for (const char* operation :
             {"s_and_b32 vcc_lo, s21, vcc_hi\n", "s_andn2_b32 vcc_lo, vcc_hi, s21\n",
              "s_xor_b32 vcc_hi, s21, vcc_hi\n"}) {
            const std::string text = "s_mov_b32 s23, 0x1236\ns_mov_b32 vcc_lo, 0\n" +
                                     std::string(setup) + kLoop + operation + kBranch;
            const Outcome out = run(text, GetParam());
            EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << operation << out.detail;
        }
}

// A half of a lane mask is no such number: its SCC needs the whole wave.
TEST_P(VccNumberScc, AHalfOfAMaskIsNeverGuessed) {
    for (const char* lanes : {"40", "0"}) {
        const std::string text = "s_mov_b32 s23, 0x12ff\n" + std::string(kLoop) +
                                 "v_cmp_gt_u32_e32 vcc, " + lanes +
                                 ", v0\ns_and_b32 vcc_lo, s21, vcc_hi\n" + kBranch;
        const Outcome out = run(text, GetParam());
        EXPECT_FALSE(is_failure(out.verdict)) << out.detail;
    }
}

INSTANTIATE_TEST_SUITE_P(Targets, VccNumberScc, testing::ValuesIn(kTargets), [](const auto& test) {
    std::string text(name(test.param));
    for (char& c : text)
        if (c == '-') c = '_';
    return text;
});
}   // namespace
