// S_CBRANCH_VCCZ skips when both words of VCC are zero. A pixel program may read those words after
// the skip as numbers: Beast copies a saved lane mask into VCC, skips a block that loads a constant
// into VCC_LO, and multiplies by VCC_LO behind it. The skipped path's number is zero, not lost.
// Each program goes through the check against a 64-lane wave (tools/shader_fuzz).
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {
using namespace prosper::shader_fuzz;

struct Case {
    const char* name;
    std::string text;
};

// s[4:5] = the lanes where v0 >= `first`; none of them when `first` is out of reach.
std::string saved_mask(const char* first) {
    return std::string("v_cmp_le_u32_e64 s[4:5], ") + first + ", v0\n";
}
constexpr const char* kSkippedLoad = "s_mov_b64 vcc, s[4:5]\n"
                                     "s_cbranch_vccz L1\n"
                                     "s_mov_b32 vcc_lo, 9\n"
                                     "s_mov_b32 vcc_hi, 7\n"
                                     "L1:\n";
constexpr const char* kReadBoth = "v_add_nc_u32_e32 v3, vcc_lo, v0\n"
                                  "v_add_nc_u32_e32 v3, vcc_hi, v3\n";
// Again while a lane has v0 + s12 below 3, with the counter kept in VCC meanwhile.
constexpr const char* kCountingLoop = "v_add_nc_u32_e32 v4, s12, v0\nv_cmp_gt_u32_e32 vcc, 3, v4\n"
                                      "s_cbranch_vccz L2\ns_add_i32 vcc_lo, s12, 1\n"
                                      "s_and_b32 vcc_hi, s12, 3\ns_mov_b32 s12, vcc_lo\n"
                                      "s_branch L1\nL2:\n";

class FragmentEmptyVcc : public testing::TestWithParam<Case> {};
}   // namespace

TEST_P(FragmentEmptyVcc, WordsAreZeroOnTheSkippedPath) {
    std::string error;
    const auto body = parse(GetParam().text, error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, Target::Pixel64);
    EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << out.detail;
}

INSTANTIATE_TEST_SUITE_P(
    Programs, FragmentEmptyVcc,
    testing::Values(
        Case{"skipped", std::string("v_cmp_gt_u32_e64 s[4:5], 0, v0\n") + kSkippedLoad + kReadBoth},
        Case{"not_skipped", saved_mask("0") + kSkippedLoad + kReadBoth},
        Case{"some_lanes", saved_mask("5") + kSkippedLoad + kReadBoth},
        // The block writes one word only: the other is still the mask's on the path through it.
        Case{"one_word_written",
             saved_mask("5") +
                 "s_mov_b64 vcc, s[4:5]\ns_cbranch_vccz L1\ns_mov_b32 vcc_lo, 9\nL1:\n" +
                 kReadBoth},
        // Only the word that both paths have as a number is read behind the branch.
        Case{"one_word_read",
             saved_mask("5") +
                 "s_mov_b64 vcc, s[4:5]\ns_cbranch_vccz L1\ns_mul_i32 vcc_lo, 9, 1\nL1:\n"
                 "v_add_nc_u32_e32 v3, vcc_lo, v0\n"},
        // A number computed into one half ends the mask. A later reader of the mask must not get the
        // old one, but one of the number and the half that is left.
        Case{"half_a_mask_replaced", saved_mask("5") +
                                         "s_mov_b64 vcc, s[4:5]\ns_mul_i32 vcc_hi, 9, 1\n"
                                         "v_cndmask_b32_e64 v3, 3, 7, vcc\n"},
        // A half reloaded from a lane ends the comparison that was in VCC in the same way.
        Case{"half_a_mask_reloaded",
             saved_mask("5") + "v_writelane_b32 v5, exec_hi, 0\ns_mov_b64 vcc, s[4:5]\n"
                               "v_readlane_b32 vcc_hi, v5, 0\nv_cndmask_b32_e64 v3, 3, 7, vcc\n"},
        // The branch that is taken when VCC is NOT empty proves nothing about its words.
        Case{"skips_when_set",
             saved_mask("5") +
                 "s_mov_b64 vcc, s[4:5]\ns_cbranch_vccnz L1\ns_mov_b32 vcc_lo, 9\n"
                 "s_mov_b32 vcc_hi, 7\nL1:\n" +
                 kReadBoth},
        // A loop whose body keeps numbers in VCC: behind it, and in front of its test, are a mask's.
        Case{"read_behind_a_loop",
             std::string("s_mov_b32 s12, 0\nL1:\n") + kCountingLoop + kReadBoth},
        Case{"read_in_a_loop_header", std::string("s_mov_b32 s12, 0\nv_mov_b32_e32 v3, 0\n"
                                                  "v_cmp_gt_u32_e32 vcc, 5, v0\nL1:\n"
                                                  "v_add_nc_u32_e32 v3, vcc_lo, v3\n") +
                                          kCountingLoop},
        // The skipped path runs a block of its own, which reads the words.
        Case{"read_in_an_else_block",
             saved_mask("5") +
                 "v_mov_b32_e32 v3, 0\ns_mov_b64 vcc, s[4:5]\ns_cbranch_vccz L1\n"
                 "v_mov_b32_e32 v3, 4\ns_branch L2\nL1:\n" +
                 kReadBoth + "L2:\n"}),
    [](const auto& test) { return std::string(test.param.name); });
