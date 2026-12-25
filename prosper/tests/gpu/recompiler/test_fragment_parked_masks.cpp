// A pixel program that runs out of SGPRs parks a lane mask in V_WRITELANE lanes, half by half, and
// takes it back later. The mask stays a mask through that: rdna2_parked_mask_reloads.hpp. A half
// that is read as a number, or whose other half is gone, is a number and has to be one.
// Each program goes through the check against a 64-lane wave (tools/shader_fuzz).
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {
using namespace prosper::shader_fuzz;

struct Case {
    const char* name;
    std::string text;
    Verdict verdict = Verdict::Pass;
};

std::vector<Case> cases() {
    const std::string kMask = "v_mov_b32_e32 v9, 0\n"
                              "v_mov_b32_e32 v3, 0\n"
                              "v_cmp_le_u32_e64 s[4:5], 5, v0\n";
    const std::string kPark = "v_writelane_b32 v9, s4, 3\n"
                              "v_writelane_b32 v9, s5, 4\n";
    const std::string kClobber = "s_mov_b32 s4, 7\n"
                                 "s_mov_b32 s5, 9\n";
    const std::string kReload = "v_readlane_b32 s6, v9, 3\n"
                                "v_readlane_b32 s7, v9, 4\n";
    const std::string kReloadSwapped = "v_readlane_b32 s6, v9, 4\n"
                                       "v_readlane_b32 s7, v9, 3\n";
    const std::string kParkOverwritten = "v_writelane_b32 v9, s4, 3\n"
                                         "s_mov_b32 s4, 7\n"
                                         "v_writelane_b32 v9, s5, 4\n"
                                         "s_mov_b32 s5, 9\n";
    const std::string kParkTwo = "v_writelane_b32 v9, s4, 3\n"
                                 "v_cmp_le_u32_e64 s[4:5], 9, v0\n"
                                 "v_writelane_b32 v9, s5, 4\n";
    const std::string kReadBoth = "v_add_nc_u32_e32 v3, s6, v0\n"
                                  "v_xor_b32_e32 v3, s7, v3\n";
    const std::string kIntoExec = "s_mov_b64 s[16:17], exec\n"
                                  "s_and_b64 exec, exec, s[6:7]\n"
                                  "v_mov_b32_e32 v3, 8\n"
                                  "s_mov_b64 exec, s[16:17]\n";
    const std::string kSelect = "v_cndmask_b32_e64 v3, 1, 2, s[6:7]\n";
    return {
        Case{"reloaded", kMask + kPark + kClobber + kReload + kSelect},
        Case{"into_exec", kMask + kPark + kClobber + kReload +
                              "s_and_saveexec_b64 s[8:9], s[6:7]\nv_mov_b32_e32 v3, 4\n"
                              "s_mov_b64 exec, s[8:9]\n"},
        Case{"half_copied_by_a_move", kMask + "v_writelane_b32 v9, s5, 4\ns_mov_b32 s6, s4\n" +
                                          kClobber + "v_readlane_b32 s7, v9, 4\n" + kSelect},
        // The halves are read as numbers after all.
        Case{"read_as_a_number",
             kMask + kPark + kClobber + kReload + "v_add_nc_u32_e32 v3, s6, v0\n"},
        // s4 is another value by the time s5 is parked: the reloaded pair is two numbers.
        Case{"other_half_overwritten_first", kMask + kParkOverwritten + kReload + kReadBoth},
        Case{"halves_of_two_masks", kMask + kParkTwo + kClobber + kReload + kReadBoth},
        Case{"halves_swapped", kMask + kPark + kClobber + kReloadSwapped + kReadBoth},
        // Two numbers are no mask to select with.
        Case{"overwritten_as_a_mask", kMask + kParkOverwritten + kReload + kSelect,
             Verdict::Refused},
        Case{"two_masks_as_one", kMask + kParkTwo + kClobber + kReload + kSelect, Verdict::Refused},
        Case{"swapped_as_a_mask", kMask + kPark + kClobber + kReloadSwapped + kSelect,
             Verdict::Refused},
        // A 64-bit AND into EXEC takes any two words, and its result is never read as a number.
        Case{"half_and_a_number_into_exec",
             kMask + "v_writelane_b32 v9, s4, 3\ns_mov_b32 s7, 0\nv_readlane_b32 s6, v9, 3\n" +
                 kIntoExec},
        Case{"high_half_as_the_low_one",
             kMask + "v_writelane_b32 v9, s5, 3\ns_mov_b32 s7, 0\nv_readlane_b32 s6, v9, 3\n" +
                 kIntoExec},
        Case{"halves_of_two_masks_into_exec", kMask + kParkTwo + kClobber + kReload + kIntoExec},
        Case{"used_before_the_second_half", kMask + kPark + kClobber +
                                                "s_mov_b32 s7, 0\nv_readlane_b32 s6, v9, 3\n" +
                                                kIntoExec + "v_readlane_b32 s7, v9, 4\n"},
        Case{"half_of_exec",
             kMask +
                 "s_mov_b64 s[10:11], exec\ns_mov_b64 exec, s[4:5]\n"
                 "v_writelane_b32 v9, exec_lo, 3\ns_mov_b64 exec, s[10:11]\n"
                 "s_mov_b32 s7, 0\nv_readlane_b32 s6, v9, 3\n" +
                 kIntoExec,
             Verdict::Refused},
        // Control flow without a structure: the parked mask goes from one dispatcher case to another.
        Case{"through_the_dispatcher",
             kMask + kPark +
                 "s_mov_b32 s12, 0\ns_cmp_eq_u32 s12, 0\ns_cbranch_scc0 L5\ns_branch L6\n"
                 "L1:\nL5:\nv_mov_b32_e32 v3, 7\nL6:\ns_add_u32 s12, s12, 1\n"
                 "s_cmp_lt_u32 s12, 2\ns_cbranch_scc1 L1\n" +
                 kReload + kIntoExec},
        Case{"parked_on_both_sides_of_a_branch",
             kMask + "v_cmp_gt_u32_e32 vcc, 5, v0\ns_cbranch_vccz L1\n" + kPark +
                 "s_branch L2\nL1:\n" + kPark + "L2:\n" + kClobber + kReload + kSelect},
        // Every pass parks another mask, and nothing carries the last one out of the loop.
        Case{"parked_in_a_loop",
             kMask +
                 "s_mov_b32 s12, 0\nL1:\nv_add_nc_u32_e32 v4, s12, v0\n"
                 "v_cmp_le_u32_e64 s[4:5], 5, v4\n" +
                 kPark + "s_add_u32 s12, s12, 1\ns_cmp_lt_u32 s12, 3\ns_cbranch_scc1 L1\n" +
                 kClobber + kReload + kSelect,
             Verdict::Refused}};
}

class FragmentParkedMask : public testing::TestWithParam<Case> {};
}   // namespace

TEST_P(FragmentParkedMask, ComesBackAsTheMaskItWas) {
    std::string error;
    const auto body = parse(GetParam().text, error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, Target::Pixel64);
    EXPECT_EQ(name(out.verdict), name(GetParam().verdict)) << out.detail;
}

INSTANTIATE_TEST_SUITE_P(Programs, FragmentParkedMask, testing::ValuesIn(cases()),
                         [](const auto& test) { return std::string(test.param.name); });

// v_cmp_*_u64 vcc, mask, 0: which lanes the mask holds is lost, whether it holds one is not. The mask
// has a bit in some lanes, in none, or in lane 40 alone, and only some lanes ask.
TEST(MaskAgainstZero, IsTheAnswerOfAWholeWave) {
    const std::string kStart = "v_mov_b32_e32 v3, 0\n";
    for (const Target target : kTargets)
        for (const char* set :
             {"v_cmp_le_u32_e64 s[4:5], 5, v0\n", "v_cmp_gt_u32_e64 s[4:5], 0, v0\n",
              "v_cmp_eq_u32_e64 s[4:5], 40, v0\n"})
            for (const char* ask : {"lt_u64_e64 vcc, 0, s[4:5]", "eq_u64_e64 vcc, s[4:5], 0",
                                    "le_u64_e64 vcc, s[4:5], 0", "gt_u64_e64 vcc, s[4:5], 0",
                                    "ne_u64_e64 vcc, 0, s[4:5]", "ge_u64_e64 vcc, 0, s[4:5]"}) {
                std::string error;
                const std::string text = kStart + set + "s_and_b64 s[4:5], s[4:5], s[4:5]\nv_cmp_" +
                                         ask + "\nv_cndmask_b32_e64 v3, 1, 2, vcc\n";
                const auto body = parse(text, error);
                if (!body) FAIL() << error << text;
                const Outcome out = Harness{}.run(*body, target);
                EXPECT_EQ(name(out.verdict), name(Verdict::Pass))
                    << name(target) << " " << set << ask << ": " << out.detail;
            }
}
