// Lane masks of a pixel program with 32-lane waves. A mask is one SGPR there, so the same register holds
// a mask now and a number later, and nothing but the program's flow says which. Resident Evil Village,
// Onimusha and the other games with RE Engine compile their pixel programs this way.
// A refused case is a gap, not a contract: there the word of the mask is read as a number.
// Each program goes through the check against a 32-lane wave (tools/shader_fuzz).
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
                              "v_cmp_le_u32_e64 s4, 5, v0\n";
    const std::string kPark = "v_writelane_b32 v9, s4, 3\ns_mov_b32 s4, 7\n";
    const std::string kReload = "v_readlane_b32 s6, v9, 3\n";
    const std::string kSelect = "v_cndmask_b32_e64 v3, 1, 2, s6\n";
    const std::string kAdd = "v_add_nc_u32_e32 v3, s6, v3\n";
    // Two exits into one block, which only the dispatcher can express.
    const std::string kDispatcher = "s_mov_b32 s12, 0\ns_cmp_eq_u32 s12, 0\ns_cbranch_scc0 L5\n"
                                    "s_branch L6\nL1:\nL5:\nv_mov_b32_e32 v3, 7\nL6:\n"
                                    "s_add_u32 s12, s12, 1\ns_cmp_lt_u32 s12, 2\n"
                                    "s_cbranch_scc1 L1\n";
    const std::string kIf = "v_cmp_gt_u32_e32 vcc, 9, v0\ns_cbranch_vccz L1\n";
    return {
        Case{"reloaded", kMask + kPark + kReload + kSelect},
        Case{"read_as_a_number", kMask + kPark + kReload + kAdd, Verdict::Refused},
        Case{"reloaded_and_read_both_ways", kMask + kPark + kReload + kSelect + kAdd,
             Verdict::Refused},
        Case{"exec_parked", kMask + "v_writelane_b32 v9, exec_lo, 3\n" + kReload + kSelect + kAdd,
             Verdict::Refused},
        Case{"number_parked", kMask + "s_mov_b32 s4, 7\n" + kPark + kReload + kAdd},
        // The register held a mask before a number was loaded into it.
        Case{"number_reloaded_over_a_mask",
             kMask + "s_mov_b32 s6, s4\ns_mov_b32 s5, 12\nv_writelane_b32 v9, s5, 3\n" + kReload +
                 kAdd},
        Case{"reloaded_through_the_dispatcher", kMask + kPark + kDispatcher + kReload + kSelect},
        Case{"number_through_the_dispatcher", kMask + kPark + kDispatcher + kReload + kAdd,
             Verdict::Refused},
        // The hardware wraps a selector past the wave: 36 is lane 4 and 35 is lane 3.
        Case{"selector_past_the_wave",
             "v_add_nc_u32_e32 v3, 47, v0\ns_mov_b32 s15, 9\nv_writelane_b32 v3, s15, 36\n"},
        Case{"spill_past_the_wave",
             "v_mov_b32_e32 v3, 0\ns_mov_b32 s5, 12\ns_mov_b32 s7, 9\nv_writelane_b32 v9, s5, 3\n"
             "v_writelane_b32 v9, s7, 35\n" +
                 kReload + kAdd},
        // Astro Bot's light loop: nothing reads the mask any more when the loop takes its register.
        Case{"loop_reuses_the_register_of_a_dead_mask",
             "v_cmp_gt_u32_e32 vcc, 9, v0\nv_cndmask_b32_e32 v3, v0, v0, vcc\ns_mov_b32 s12, "
             "0\nL1:\n"
             "s_mul_i32 vcc_lo, s12, 64\nv_add_nc_u32_e32 v3, vcc_lo, v3\ns_add_u32 s12, s12, 1\n"
             "s_cmp_lt_u32 s12, 3\ns_cbranch_scc1 L1\n"},
        Case{"first_lane_of_a_mask", kMask + "s_ff1_i32_b32 s6, s4\n" + kAdd},
        Case{"first_lane_of_exec", kMask +
                                       "s_and_saveexec_b32 s8, s4\ns_ff1_i32_b32 s6, exec_lo\n"
                                       "s_mov_b32 exec_lo, s8\n" +
                                       kAdd},
        Case{"first_lane_of_a_waterfall",
             kMask +
                 "s_mov_b32 s8, exec_lo\nL1:\ns_ff1_i32_b32 s6, s4\ns_lshl_b32 s7, 1, s6\n"
                 "s_andn2_b32 s4, s4, s7\n" +
                 kAdd + "s_cmp_lg_u32 s4, 0\ns_cbranch_scc1 L1\n",
             Verdict::Refused},
        Case{"lanes_counted", kMask + "s_bcnt1_i32_b32 s6, s4\n" + kAdd, Verdict::Refused},
        // What one side leaves in the register is not read after the join.
        Case{"mask_dead_after_an_if", kMask + kIf +
                                          "s_mov_b32 s4, 3\n"
                                          "v_add_nc_u32_e32 v3, s4, v3\nL1:\n"
                                          "s_mov_b32 s6, 4\n" +
                                          kAdd},
        Case{"mask_dead_after_an_else",
             kMask + kIf +
                 "v_cmp_le_u32_e64 s4, 3, v0\nv_cndmask_b32_e64 v3, 1, 2, s4\n"
                 "s_branch L2\nL1:\ns_mov_b32 s4, 9\nv_mov_b32_e32 v3, s4\nL2:\n"
                 "s_mov_b32 s6, 4\n" +
                 kAdd},
        Case{"mask_kept_by_both_sides",
             kMask + kIf + "v_cmp_le_u32_e64 s4, 3, v0\nL1:\ns_mov_b32 s6, s4\n" + kSelect},
        Case{"compared_with_exec",
             kMask + "s_xor_b32 s5, s4, exec_lo\nv_cmp_ne_u32_e64 s6, 0, s5\n" + kSelect,
             Verdict::Refused},
    };
}

class Wave32PixelMasks : public testing::TestWithParam<Case> {};
}   // namespace

TEST_P(Wave32PixelMasks, MatchTheModel) {
    std::string error;
    const auto body = parse(GetParam().text, error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, Target::Pixel32);
    EXPECT_EQ(name(out.verdict), name(GetParam().verdict)) << out.detail;
}
INSTANTIATE_TEST_SUITE_P(Programs, Wave32PixelMasks, testing::ValuesIn(cases()),
                         [](const auto& test) { return std::string(test.param.name); });
