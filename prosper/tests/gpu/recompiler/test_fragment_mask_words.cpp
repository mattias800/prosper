// Pixel programs that read a lane mask as the two dwords it is: as a number, for its first set lane,
// or to count lanes. RE Engine writes its texture feedback this way (Requiem ps 0x211203e400, Onimusha
// ps 0x2112ab6500). Where the structured body does not have the words, the attempt named
// mask-words-by-ballot takes them from the wave.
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
    return {
        {"VccIsReadAsANumber", "v_cmp_gt_u32_e32 vcc, 37, v0\n"
                               "v_mov_b32_e32 v2, vcc_lo\n"
                               "v_mov_b32_e32 v4, vcc_hi\n"
                               "v_lshlrev_b32_e32 v4, 1, v4\n"
                               "v_xor_b32_e32 v3, v2, v4\n"},
        {"AWaterfallReadsItsVcc", "v_mov_b32_e32 v3, 0\n"
                                  "v_mov_b32_e32 v2, 0\n"
                                  "v_mov_b32_e32 v4, 0\n"
                                  "v_and_b32_e32 v8, 3, v0\n"
                                  "s_mov_b64 s[16:17], exec\n"
                                  "L1:\n"
                                  "v_readfirstlane_b32 vcc_lo, v8\n"
                                  "v_cmp_eq_u32_e32 vcc, vcc_lo, v8\n"
                                  "v_mov_b32_e32 v2, vcc_lo\n"
                                  "v_mov_b32_e32 v4, vcc_hi\n"
                                  "s_not_b64 vcc, vcc\n"
                                  "s_and_b64 exec, exec, vcc\n"
                                  "s_cbranch_execnz L1\n"
                                  "s_mov_b64 exec, s[16:17]\n"
                                  "v_lshlrev_b32_e32 v4, 1, v4\n"
                                  "v_xor_b32_e32 v3, v2, v4\n"},
        {"LanesThatLeftTheLoopKeepTheirBits", "v_mov_b32_e32 v3, 0\n"
                                              "v_mov_b32_e32 v8, v0\n"
                                              "s_mov_b64 s[16:17], exec\n"
                                              "v_cmp_gt_u32_e32 vcc, 37, v0\n"
                                              "L1:\n"
                                              "v_mov_b32_e32 v2, vcc_lo\n"
                                              "v_mov_b32_e32 v4, vcc_hi\n"
                                              "v_xor_b32_e32 v3, v2, v3\n"
                                              "v_add_nc_u32_e32 v3, v4, v3\n"
                                              "v_lshrrev_b32_e32 v8, 1, v8\n"
                                              "v_cmp_ne_u32_e64 s[4:5], 0, v8\n"
                                              "s_and_b64 exec, exec, s[4:5]\n"
                                              "s_cbranch_execnz L1\n"
                                              "s_mov_b64 exec, s[16:17]\n"},
        {"TheFirstSetLaneOfAMaskThatShrinks", "v_mov_b32_e32 v2, 0\n"
                                              "v_mov_b32_e32 v3, 0\n"
                                              "v_and_b32_e32 v8, 3, v0\n"
                                              "s_mov_b64 s[8:9], exec\n"
                                              "s_mov_b64 s[0:1], exec\n"
                                              "s_mov_b32 s6, 0\n"
                                              "L1:\n"
                                              "s_ff1_i32_b64 s7, s[0:1]\n"
                                              "v_add_nc_u32_e32 v3, s7, v3\n"
                                              "v_cmp_eq_u32_e32 vcc, s7, v0\n"
                                              "s_andn2_b64 s[0:1], s[0:1], vcc\n"
                                              "s_add_i32 s6, s6, 1\n"
                                              "s_cmp_lt_u32 s6, 5\n"
                                              "s_cbranch_scc1 L1\n"},
        {"TheLoopEndsWhenTheMaskIsEmpty", "v_mov_b32_e32 v2, 0\n"
                                          "v_mov_b32_e32 v3, 0\n"
                                          "v_and_b32_e32 v8, 3, v0\n"
                                          "s_mov_b64 s[8:9], exec\n"
                                          "s_mov_b64 s[0:1], exec\n"
                                          "s_mov_b32 s6, 0\n"
                                          "L1:\n"
                                          "s_ff1_i32_b64 s7, s[0:1]\n"
                                          "v_add_nc_u32_e32 v3, s7, v3\n"
                                          "v_cmp_eq_u32_e32 vcc, s7, v0\n"
                                          "s_andn2_b64 s[0:1], s[0:1], vcc\n"
                                          "s_add_i32 s6, s6, 1\n"
                                          "s_cmp_lg_u64 s[0:1], 0\n"
                                          "s_cbranch_scc1 L1\n"},
        {"LanesTakeTheirTurnByValue", "v_mov_b32_e32 v2, 0\n"
                                      "v_mov_b32_e32 v3, 0\n"
                                      "v_and_b32_e32 v8, 3, v0\n"
                                      "s_mov_b64 s[8:9], exec\n"
                                      "s_mov_b64 s[0:1], exec\n"
                                      "s_mov_b32 s6, 0\n"
                                      "L1:\n"
                                      "s_ff1_i32_b64 s7, s[0:1]\n"
                                      "v_readlane_b32 s7, v8, s7\n"
                                      "v_cmp_eq_u32_e32 vcc, s7, v8\n"
                                      "v_mov_b32_e32 v3, s6\n"
                                      "s_andn2_b64 s[0:1], s[0:1], vcc\n"
                                      "s_add_i32 s6, s6, 1\n"
                                      "s_cmp_lt_u32 s6, 5\n"
                                      "s_cbranch_scc1 L1\n"},
        {"EachGroupCountsItsLanes", "v_mov_b32_e32 v2, 0\n"
                                    "v_mov_b32_e32 v3, 0\n"
                                    "v_and_b32_e32 v8, 3, v0\n"
                                    "s_mov_b64 s[8:9], exec\n"
                                    "s_mov_b64 s[0:1], exec\n"
                                    "s_mov_b32 s6, 0\n"
                                    "L1:\n"
                                    "s_ff1_i32_b64 vcc_lo, s[0:1]\n"
                                    "v_readlane_b32 vcc_lo, v8, vcc_lo\n"
                                    "v_cmp_eq_u32_e32 vcc, vcc_lo, v8\n"
                                    "s_and_saveexec_b64 s[4:5], vcc\n"
                                    "v_mbcnt_hi_u32_b32 v3, vcc_hi, 0\n"
                                    "v_mov_b32_e32 v2, s6\n"
                                    "v_mbcnt_lo_u32_b32 v3, vcc_lo, v3\n"
                                    "s_andn2_b64 s[0:1], s[0:1], vcc\n"
                                    "s_mov_b64 exec, s[4:5]\n"
                                    "s_add_i32 s6, s6, 1\n"
                                    "s_cmp_lg_u64 s[0:1], 0\n"
                                    "s_cbranch_scc1 L1\n"
                                    "v_lshlrev_b32_e32 v2, 8, v2\n"
                                    "v_or_b32_e32 v3, v2, v3\n"},
        {"EachGroupCountsItsLanesBehindABranch", "v_mov_b32_e32 v2, 0\n"
                                                 "v_mov_b32_e32 v3, 0\n"
                                                 "v_and_b32_e32 v8, 3, v0\n"
                                                 "s_mov_b64 s[8:9], exec\n"
                                                 "v_cmpx_ne_u32_e32 5, v0\n"
                                                 "s_cbranch_execz L2\n"
                                                 "s_mov_b64 s[0:1], exec\n"
                                                 "s_mov_b32 s6, 0\n"
                                                 "L1:\n"
                                                 "s_ff1_i32_b64 vcc_lo, s[0:1]\n"
                                                 "v_readlane_b32 vcc_lo, v8, vcc_lo\n"
                                                 "v_cmp_eq_u32_e32 vcc, vcc_lo, v8\n"
                                                 "s_and_saveexec_b64 s[4:5], vcc\n"
                                                 "v_mbcnt_hi_u32_b32 v3, vcc_hi, 0\n"
                                                 "v_mov_b32_e32 v2, s6\n"
                                                 "v_mbcnt_lo_u32_b32 v3, vcc_lo, v3\n"
                                                 "s_andn2_b64 s[0:1], s[0:1], vcc\n"
                                                 "s_mov_b64 exec, s[4:5]\n"
                                                 "s_add_i32 s6, s6, 1\n"
                                                 "s_cmp_lg_u64 s[0:1], 0\n"
                                                 "s_cbranch_scc1 L1\n"
                                                 "v_lshlrev_b32_e32 v2, 8, v2\n"
                                                 "v_or_b32_e32 v3, v2, v3\n"
                                                 "L2:\n"
                                                 "s_mov_b64 exec, s[8:9]\n"},
        // Requiem ps 0x22a744f800: the loop goes round by the flag in v10 (direct_loops.hpp), and v6 has
        // a value in every lane because every lane was served.
        {"AFlagSendsTheWaterfallRound", "v_mov_b32_e32 v3, 0\n"
                                        "v_and_b32_e32 v9, 3, v0\n"
                                        "v_mov_b32_e32 v10, 0\n"
                                        "s_mov_b64 s[6:7], exec\n"
                                        "s_mov_b64 s[4:5], exec\n"
                                        "L1:\n"
                                        "v_cmpx_eq_u32_e32 0, v10\n"
                                        "s_cbranch_execz L2\n"
                                        "s_ff1_i32_b64 vcc_lo, s[6:7]\n"
                                        "v_readlane_b32 vcc_lo, v9, vcc_lo\n"
                                        "v_cmp_eq_u32_e64 s[8:9], vcc_lo, v9\n"
                                        "v_mov_b32_e32 v6, vcc_lo\n"
                                        "v_cndmask_b32_e64 v10, 1, 2, s[8:9]\n"
                                        "s_andn2_b64 s[6:7], s[6:7], s[8:9]\n"
                                        "v_cmpx_eq_u32_e32 1, v10\n"
                                        "s_cbranch_execz L2\n"
                                        "s_cmp_lg_u64 s[6:7], 0\n"
                                        "s_cselect_b64 vcc, exec, 0\n"
                                        "v_cndmask_b32_e64 v10, 3, 0, vcc\n"
                                        "s_branch L1\n"
                                        "L2:\n"
                                        "s_mov_b64 exec, s[4:5]\n"
                                        "v_cmp_le_u32_e32 vcc, 2, v6\n"
                                        "v_cndmask_b32_e64 v3, 40, 50, vcc\n"
                                        "v_add_nc_u32_e32 v3, v6, v3\n"},
        {"ALaneCountsTheOnesBeforeIt", "v_mov_b32_e32 v3, 0\n"
                                       "v_cmp_gt_u32_e32 vcc, 9, v0\n"
                                       "v_mbcnt_lo_u32_b32 v3, vcc_lo, v3\n"
                                       "v_mbcnt_hi_u32_b32 v3, vcc_hi, v3\n"},
    };
}

class FragmentMaskWords : public testing::TestWithParam<Case> {};
}   // namespace

TEST_P(FragmentMaskWords, AreThoseOfTheWave) {
    std::string error;
    const auto body = parse(GetParam().text, error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, Target::Pixel64);
    EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << out.detail;
}

INSTANTIATE_TEST_SUITE_P(Programs, FragmentMaskWords, testing::ValuesIn(cases()),
                         [](const auto& test) { return std::string(test.param.name); });
