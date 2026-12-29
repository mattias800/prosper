// A pixel program that runs out of SGPRs parks a lane mask in V_WRITELANE lanes, half by half, and
// takes it back later, or copies it with two S_MOV_B32. The mask stays a mask through that:
// rdna2_parked_mask_reloads.hpp. So does a half that is parked after its register pair has begun to
// take another value. A half that is read as a number is a number and has to be one.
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
    const std::string kCopy = "s_mov_b32 s6, s4\ns_mov_b32 s7, s5\n";
    const std::string kNewMask = "v_cmp_le_u32_e64 s[4:5], 9, v0\n";
    const std::string kAddBoth = "v_add_nc_u32_e32 v3, s6, v3\nv_xor_b32_e32 v3, s7, v3\n";
    const std::string kSelect = "v_cndmask_b32_e64 v3, 1, 2, s[6:7]\n";
    const std::string kEarlyOut = "v_mov_b32_e32 v3, 0\n"
                                  "s_mov_b64 s[16:17], exec\n"
                                  "v_cmpx_lt_u32_e32 2, v0\n"
                                  "s_cbranch_execz L9\n";
    const std::string kEnd = "L9:\ns_mov_b64 exec, s[16:17]\n";
    const auto two_parked = [&](const std::string& op) {
        return kMask + kPark +
               "v_cmp_gt_u32_e64 s[4:5], 40, v0\n"
               "v_writelane_b32 v9, s4, 5\nv_writelane_b32 v9, s5, 6\n" +
               kClobber + kReload + "v_readlane_b32 s10, v9, 5\nv_readlane_b32 s11, v9, 6\n" + op +
               " s[4:5], s[6:7], s[10:11]\n" + kPark + kClobber + kReload;
    };
    const std::string kLoop = "v_mov_b32_e32 v9, 0\n"
                              "v_mov_b32_e32 v3, 0\n"
                              "s_mov_b32 s12, 0\n"
                              "s_mov_b32 s13, 6\n"
                              "v_writelane_b32 v9, s13, 3\n"
                              "v_writelane_b32 v9, s13, 4\n"
                              "L1:\n"
                              "v_add_nc_u32_e32 v4, s12, v0\n"
                              "v_cmp_le_u32_e64 s[4:5], 5, v4\n";
    const std::string kSum = "v_cndmask_b32_e64 v5, 1, 2, s[6:7]\nv_add_nc_u32_e32 v3, v3, v5\n";
    const std::string kLoopEnd = "s_add_u32 s12, s12, 1\ns_cmp_lt_u32 s12, 3\ns_cbranch_scc1 L1\n";
    return {
        Case{"reloaded", kMask + kPark + kClobber + kReload + kSelect},
        Case{"into_exec", kMask + kPark + kClobber + kReload +
                              "s_and_saveexec_b64 s[8:9], s[6:7]\nv_mov_b32_e32 v3, 4\n"
                              "s_mov_b64 exec, s[8:9]\n"},
        Case{"half_copied_by_a_move", kMask + "v_writelane_b32 v9, s5, 4\ns_mov_b32 s6, s4\n" +
                                          kClobber + "v_readlane_b32 s7, v9, 4\n" + kSelect},
        // Both halves copied by moves, with no lane in between (The Forgotten City's ground).
        Case{"copied_by_two_moves", kMask + kCopy + kNewMask + kSelect},
        Case{"copied_there_and_back", kMask + kCopy + kNewMask +
                                          "s_mov_b32 s4, s6\ns_mov_b32 s5, s7\n" +
                                          "v_cndmask_b32_e64 v3, 1, 2, s[4:5]\n"},
        Case{"copied_and_read_as_numbers", kMask + kCopy + kNewMask + kSelect + kAddBoth},
        Case{"vcc_copied_by_two_moves",
             kMask +
                 "v_cmp_gt_u32_e32 vcc, 40, v0\ns_mov_b32 s6, vcc_lo\ns_mov_b32 s7, vcc_hi\n"
                 "v_cmp_gt_u32_e32 vcc, 9, v0\n" +
                 kSelect},
        Case{"exec_copied_by_two_moves",
             kMask +
                 "s_mov_b64 s[10:11], exec\ns_mov_b64 exec, s[4:5]\n"
                 "s_mov_b32 s6, exec_lo\ns_mov_b32 s7, exec_hi\ns_mov_b64 exec, s[10:11]\n" +
                 kSelect},
        Case{"copied_in_a_loop", kLoop + kCopy + kNewMask + kSum + kLoopEnd},
        // Parked and taken back on every trip, from an EXEC that was not a reload on the first.
        Case{"exec_parked_in_a_loop",
             "v_mov_b32_e32 v9, 0\nv_mov_b32_e32 v3, 0\ns_mov_b32 s12, 0\n"
             "s_mov_b64 s[16:17], exec\ns_cmp_eq_u32 s12, 0\ns_cbranch_scc1 L5\n"
             "L1:\nv_add_nc_u32_e32 v3, 1, v3\nL5:\n"
             "v_writelane_b32 v9, exec_hi, 4\nv_add_nc_u32_e32 v4, s12, v0\n"
             "v_writelane_b32 v9, exec_lo, 3\nv_cmpx_le_u32_e32 5, v4\n"
             "v_add_nc_u32_e32 v3, 2, v3\n" +
                 kReload +
                 "s_mov_b64 exec, s[6:7]\ns_add_u32 s12, s12, 1\ns_cmp_lt_u32 s12, 3\n"
                 "s_cbranch_scc0 L2\ns_branch L1\nL2:\ns_mov_b64 exec, s[16:17]\n"},
        // The lane holds a number, read in a later block, and then a loop's EXEC. The jump into the
        // first loop gives the program to the dispatcher (Onimusha's pixel program 0x2111d63e00).
        Case{"number_then_exec_in_one_lane",
             "v_mov_b32_e32 v9, 0\nv_mov_b32_e32 v3, 0\ns_mov_b32 s12, 0\ns_mov_b32 s13, 6\n"
             "s_mov_b64 s[16:17], exec\nv_writelane_b32 v9, s13, 3\ns_mov_b32 s13, 1\n"
             "s_cmp_eq_u32 s12, 0\ns_cbranch_scc0 L5\ns_branch L6\n"
             "L1:\nL5:\nv_mov_b32_e32 v3, 7\nL6:\ns_add_u32 s12, s12, 1\n"
             "s_cmp_lt_u32 s12, 2\ns_cbranch_scc1 L1\n"
             "v_readlane_b32 s14, v9, 3\nv_add_nc_u32_e32 v3, s14, v3\ns_mov_b32 s12, 0\n"
             "L3:\nv_writelane_b32 v9, exec_hi, 4\nv_add_nc_u32_e32 v4, s12, v0\n"
             "v_writelane_b32 v9, exec_lo, 3\nv_cmpx_le_u32_e32 5, v4\ns_cbranch_execz L4\n"
             "v_add_nc_u32_e32 v3, 2, v3\nL4:\n" +
                 kReload +
                 "s_mov_b64 exec, s[6:7]\ns_add_u32 s12, s12, 1\ns_cmp_lt_u32 s12, 3\n"
                 "s_cbranch_scc1 L3\ns_mov_b64 exec, s[16:17]\n"},
        Case{"copied_on_one_way", kMask + kCopy +
                                      "s_mov_b32 s12, 0\ns_cmp_eq_u32 s12, 0\ns_cbranch_scc1 L1\n" +
                                      kNewMask + kCopy + "L1:\n" + kSelect},
        // The pair is halves of two masks: two numbers, or the mask that they make.
        Case{"copied_around_a_new_mask",
             kMask + "s_mov_b32 s6, s4\n" + kNewMask + "s_mov_b32 s7, s5\n" + kReadBoth},
        Case{"copied_around_a_new_mask_as_a_mask",
             kMask + "s_mov_b32 s6, s4\n" + kNewMask + "s_mov_b32 s7, s5\n" + kSelect},
        Case{"copied_swapped", kMask + "s_mov_b32 s7, s4\ns_mov_b32 s6, s5\n" + kReadBoth},
        // The halves are read as numbers after all.
        Case{"read_as_a_number",
             kMask + kPark + kClobber + kReload + "v_add_nc_u32_e32 v3, s6, v0\n"},
        // s4 is another value by the time s5 is parked; the two lanes are the mask all the same.
        Case{"other_half_overwritten_first", kMask + kParkOverwritten + kReload + kReadBoth},
        Case{"halves_of_two_masks", kMask + kParkTwo + kClobber + kReload + kReadBoth},
        Case{"halves_swapped", kMask + kPark + kClobber + kReloadSwapped + kReadBoth},
        Case{"overwritten_as_a_mask", kMask + kParkOverwritten + kReload + kSelect},
        Case{"high_half_overwritten_as_a_mask",
             kMask + "v_writelane_b32 v9, s5, 4\ns_mov_b32 s5, 7\ns_mov_b32 s13, s5\n" +
                 "v_writelane_b32 v9, s4, 3\n" + kNewMask + kReload + kSelect},
        // Kena's pixel program 0x5008c40000 parks a selected mask this way.
        Case{"selected_mask_overwritten",
             kMask + "s_mov_b32 s12, 3\ns_cmp_eq_u32 s12, 3\ns_cselect_b64 s[4:5], s[4:5], 0\n" +
                 kParkOverwritten + kReload + kSelect},
        Case{"overwritten_in_a_loop",
             kLoop + kParkOverwritten + kNewMask + kReload + kSum + kLoopEnd},
        // The first mask's low half is overwritten twice; the second mask's high half is parked.
        Case{"overwritten_after_a_new_mask",
             kMask + "v_writelane_b32 v9, s4, 3\ns_mov_b32 s4, 7\n" + kNewMask +
                 "s_mov_b32 s4, 7\nv_writelane_b32 v9, s5, 4\n" + kReload + kSelect},
        // Two numbers become a mask when something selects with them.
        Case{"overwritten_before_a_branch",
             kMask +
                 "v_writelane_b32 v9, s4, 3\ns_mov_b32 s4, 7\ns_cmp_eq_u32 s4, 7\n"
                 "s_cbranch_scc1 L1\nv_mov_b32_e32 v3, 5\nL1:\nv_writelane_b32 v9, s5, 4\n" +
                 kReload + kSelect},
        Case{"two_masks_as_one", kMask + kParkTwo + kClobber + kReload + kSelect},
        Case{"swapped_as_a_mask", kMask + kPark + kClobber + kReloadSwapped + kSelect},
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
        Case{"half_of_exec", kMask +
                                 "s_mov_b64 s[10:11], exec\ns_mov_b64 exec, s[4:5]\n"
                                 "v_writelane_b32 v9, exec_lo, 3\ns_mov_b64 exec, s[10:11]\n"
                                 "s_mov_b32 s7, 0\nv_readlane_b32 s6, v9, 3\n" +
                                 kIntoExec},
        // Half of an EXEC, or of a VCC, that is gone by the time it is parked.
        Case{"exec_overwritten", kMask +
                                     "s_mov_b64 s[10:11], exec\ns_mov_b64 exec, s[4:5]\n"
                                     "v_writelane_b32 v9, exec_lo, 3\ns_mov_b32 exec_lo, 0\n"
                                     "v_writelane_b32 v9, exec_hi, 4\ns_mov_b64 exec, s[10:11]\n" +
                                     kReload + kSelect},
        Case{"vcc_overwritten", kMask +
                                    "s_mov_b64 vcc, s[4:5]\nv_writelane_b32 v9, vcc_lo, 3\n"
                                    "s_not_b32 vcc_lo, vcc_lo\nv_writelane_b32 v9, vcc_hi, 4\n" +
                                    kReload + kSelect},
        // Control flow without a structure: the parked mask goes from one dispatcher case to another.
        Case{"through_the_dispatcher",
             kMask + kPark +
                 "s_mov_b32 s12, 0\ns_cmp_eq_u32 s12, 0\ns_cbranch_scc0 L5\ns_branch L6\n"
                 "L1:\nL5:\nv_mov_b32_e32 v3, 7\nL6:\ns_add_u32 s12, s12, 1\n"
                 "s_cmp_lt_u32 s12, 2\ns_cbranch_scc1 L1\n" +
                 kReload + kIntoExec},
        Case{"overwritten_through_the_dispatcher",
             kMask + kParkOverwritten +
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
                 kClobber + kReload + kSelect},
        // Lanes 0 to 2 are not here: a compare gives them a clear bit either way.
        Case{"behind_an_early_out",
             kEarlyOut + kMask + kPark + kClobber + kReload + kReadBoth + kEnd},
        Case{"and_of_two_reloads", kEarlyOut + two_parked("s_and_b64") + kReadBoth + kEnd},
        Case{"andn2_of_two_reloads", kEarlyOut + two_parked("s_andn2_b64") + kReadBoth + kEnd},
        Case{"xnor_of_two_reloads", kEarlyOut + two_parked("s_xnor_b64") + kReadBoth + kEnd},
        // The complement has the bits of the lanes that left: both of its sources have their words.
        Case{"complement_behind_an_early_out", kEarlyOut + kMask +
                                                   "s_andn2_b64 s[4:5], s[16:17], s[4:5]\n" +
                                                   kPark + kClobber + kReload + kReadBoth + kEnd},
        // The lane holds a number in front of the loop and a mask in it. Every pass writes before it
        // reads, so nothing sees the other kind.
        Case{"number_then_mask_in_a_loop", kLoop + kPark + kClobber + kReload + kSum + kLoopEnd},
        Case{"number_read_in_the_loop",
             kLoop + "v_readlane_b32 s14, v9, 3\nv_add_nc_u32_e32 v3, s14, v3\n" + kPark +
                 kClobber + kReload + kSum + kLoopEnd},
        Case{"number_read_on_one_way", kLoop + "s_cmp_eq_u32 s12, 1\ns_cbranch_scc1 L2\n" + kPark +
                                           "L2:\n" + kClobber + kReload + kSum + kLoopEnd}};
}

class FragmentParkedMask : public testing::TestWithParam<Case> {};
}   // namespace

TEST_P(FragmentParkedMask, ComesBackAsTheMaskItWas) {
    std::string error;
    const auto body = parse(GetParam().text, error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, Target::Pixel64);
    EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << out.detail;
}

INSTANTIATE_TEST_SUITE_P(Programs, FragmentParkedMask, testing::ValuesIn(cases()),
                         [](const auto& test) { return std::string(test.param.name); });

// A compare under some lanes only, whose dwords are read where the other lanes are back. The guest
// writes the pair once for the wave; a lane that was not there must not read what it held before.
TEST(MaskWordsOfSomeLanes, AreRefusedOrTheWaves) {
    const std::string kInit = "v_mov_b32_e32 v3, 0\ns_mov_b32 s4, 0x55\ns_mov_b32 s5, 0x66\n";
    const std::string kEnter = "v_cmp_le_u32_e32 vcc, 5, v0\ns_and_saveexec_b64 s[20:21], vcc\n";
    const std::string kCompare = "v_cmp_gt_u32_e64 s[4:5], 40, v0\n";
    const std::string kRead = "v_mov_b32_e32 v3, s4\nv_xor_b32_e32 v3, s5, v3\n";
    const std::string kBack = "L1:\ns_mov_b64 exec, s[20:21]\n";
    const std::pair<const char*, std::string> programs[] = {
        {"skipped", kInit + kEnter + "s_cbranch_execz L1\n" + kCompare + kBack + kRead},
        {"no branch", kInit + kEnter + kCompare + kBack + kRead},
        {"parked", kInit + kEnter + "s_cbranch_execz L1\n" + kCompare +
                       "v_writelane_b32 v9, s4, 3\nv_writelane_b32 v9, s5, 4\n" + kBack +
                       "v_readlane_b32 s4, v9, 3\nv_readlane_b32 s5, v9, 4\n" + kRead},
        {"two arms", kInit + kEnter + "s_cbranch_execz L2\n" + kCompare +
                         "L2:\ns_andn2_b64 exec, s[20:21], exec\ns_cbranch_execz L1\n"
                         "v_cmp_gt_u32_e64 s[4:5], 3, v0\n" +
                         kBack + kRead},
        {"a number or a mask",
         "v_mov_b32_e32 v3, 0\ns_mov_b32 s4, 0x55\ns_mov_b32 s5, 0x66\n"
         "v_readfirstlane_b32 s20, v0\ns_cmp_eq_u32 s20, 3\ns_cbranch_scc0 L1\n" +
             kCompare + "L1:\nv_cndmask_b32_e64 v3, 1, 9, s[4:5]\n"},
        {"waterfall", "v_mov_b32_e32 v3, 0\nv_and_b32_e32 v2, 3, v0\ns_mov_b64 s[20:21], exec\n"
                      "s_mov_b64 s[22:23], exec\nL2:\nv_readfirstlane_b32 s6, v2\n"
                      "v_cmp_eq_u32_e64 s[4:5], s6, v2\nv_mov_b32_e32 v4, s4\n"
                      "s_and_b64 exec, exec, s[4:5]\nv_mov_b32_e32 v3, v4\n"
                      "s_andn2_b64 s[22:23], s[22:23], exec\ns_mov_b64 exec, s[22:23]\n"
                      "s_cbranch_scc1 L2\nL1:\ns_mov_b64 exec, s[20:21]\n"},
        {"waterfall vcc", "v_mov_b32_e32 v3, 0\nv_and_b32_e32 v2, 3, v0\ns_mov_b64 s[20:21], exec\n"
                          "s_mov_b64 s[22:23], exec\nL2:\nv_readfirstlane_b32 s6, v2\n"
                          "v_cmp_eq_u32_e32 vcc, s6, v2\nv_mov_b32_e32 v4, vcc_lo\n"
                          "s_and_b64 exec, exec, vcc\nv_mov_b32_e32 v3, v4\n"
                          "s_andn2_b64 s[22:23], s[22:23], exec\ns_mov_b64 exec, s[22:23]\n"
                          "s_cbranch_scc1 L2\nL1:\ns_mov_b64 exec, s[20:21]\n"},
        {"left the loop", kInit + "s_mov_b64 s[20:21], exec\ns_mov_b32 s12, 0\nL3:\n" + kCompare +
                              "s_add_u32 s12, s12, 9\nv_cmp_lt_u32_e32 vcc, s12, v0\n"
                              "s_and_b64 exec, exec, vcc\ns_cbranch_execnz L3\n" +
                              kBack + kRead}};
    for (const auto& [what, text] : programs) {
        std::string error;
        const auto body = parse(text, error);
        if (!body) FAIL() << what << ": " << error;
        const Outcome out = Harness{}.run(*body, Target::Pixel64);
        RecordProperty(what, std::string(name(out.verdict)));
        EXPECT_TRUE(out.verdict == Verdict::Pass || out.verdict == Verdict::Refused)
            << what << ": " << out.detail;
    }
}

// S_BFM_B64 of a number that may be a stand-in leaves VCC without a bit for the lane, and the next case
// of the dispatcher branches on it. It read "no lane" and ran the block that the guest skips.
// One arm of the branch makes the mask from numbers, the other keeps the one the loop came in with.
// What the arm knows of its words is not known behind the join.
TEST(MaskMadeInOneArmOfALoop, LeavesNoWordsBehindTheJoin) {
    std::string error;
    const auto body = parse("v_mov_b32_e32 v3, 0\nv_cmp_le_u32_e64 s[14:15], 30, v0\n"
                            "s_mov_b32 s18, -1\ns_mov_b32 s19, 0\ns_mov_b32 s30, 0\nL0:\n"
                            "s_mov_b64 vcc, 0\ns_cmp_gt_u32 s15, 47\ns_cbranch_scc1 L2\n"
                            "s_nor_b64 s[18:19], 0, vcc\nL2:\ns_and_b64 s[18:19], 0, s[18:19]\n"
                            "s_add_i32 s30, s30, 33\nv_cmpx_lt_u32_e32 s30, v0\n"
                            "s_cbranch_execnz L0\n",
                            error);
    ASSERT_TRUE(body) << error;
    const Outcome out = Harness{}.run(*body, Target::Pixel64);
    EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << out.detail;
}

TEST(MaskLostInADispatcher, IsNotAnEmptyMask) {
    std::string error;
    const auto body =
        parse("v_mov_b32_e32 v3, 0\nv_add_nc_u32_e32 v6, 59, v0\n"
              "L0:\ns_add_i32 s28, 1, 1\ns_cbranch_scc1 L1\ns_cmp_eq_u32 s28, 2\n"
              "s_cbranch_scc1 L1\ns_branch L0\n"
              "L1:\nv_xor_b32_e32 v3, 1, v3\nv_readfirstlane_b32 s20, v0\n"
              "v_cmp_lt_u32_e32 vcc, 41, v0\ns_mov_b32 s30, 0\n"
              "L6:\nv_cmpx_le_u32_e32 s30, v0\ns_cbranch_execz L7\n"
              "v_readlane_b32 s23, v6, 16\ns_cbranch_vccnz L8\n"
              "v_lshlrev_b32_e32 v3, 1, v3\n"
              "L8:\ns_bfm_b64 vcc, s23, 23\ns_add_i32 s30, s30, 34\ns_branch L6\nL7:\n",
              error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, Target::Pixel64);
    EXPECT_NE(name(out.verdict), name(Verdict::Wrong)) << out.detail;
}

// v_cmp_*_u64 vcc, mask, 0: which lanes the mask holds is lost, whether it holds one is not. The mask
// has a bit in some lanes, in none, or in lane 40 alone, and only some lanes ask.
TEST(MaskAgainstZero, IsTheAnswerOfAWholeWave) {
    const std::string kStart = "v_mov_b32_e32 v3, 0\n";
    for (const Target target : kWave64Targets)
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
