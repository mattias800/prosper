// What a v_writelane_b32 slot holds depends on the path. Before the first spill on a path its VGPR is an
// ordinary vector, and a slot may get half of a lane mask on one path and a number on another. Onimusha:
// Way of the Sword's pixel programs do both. Every program here runs, and gives the guest's words.
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <array>
#include <span>
#include <string>

namespace {
using namespace prosper::shader_fuzz;

void expect_pass(const std::string& text, std::span<const Target> targets) {
    std::string error;
    const auto program = parse(text, error);
    if (!program) {
        ADD_FAILURE() << error;
        return;
    }
    for (const Target target : targets) {
        const Outcome result = Harness{}.run(*program, target);
        EXPECT_EQ(name(result.verdict), name(Verdict::Pass))
            << name(target) << ": " << result.detail << "\n"
            << text;
    }
}

// The dispatcher has the whole body in Ballot64.
constexpr std::array kBallot{Target::Ballot64};
constexpr std::array kMaskWords{Target::Ballot64, Target::Pixel64};

// NOLINTNEXTLINE(bugprone-throwing-static-initialization): a short string, in a test binary
const std::string kTest = "v_readfirstlane_b32 s20, v0\ns_cmp_eq_u32 s20, 0\n";
}   // namespace

// v0 is a launch word: no instruction writes the VGPR before the spill.
TEST(LaneSlotsByPath, AVectorIsAnOrdinaryOneUntilTheFirstSpill) {
    expect_pass("v_mov_b32_e32 v3, 9\n" + kTest +
                    "s_cbranch_scc0 L0\n"
                    "v_add_nc_u32_e32 v3, 1, v0\n"
                    "L0:\n"
                    "v_writelane_b32 v0, s20, 5\n"
                    "s_cbranch_scc0 L1\n"
                    "v_readlane_b32 s24, v0, 5\n"
                    "v_add_nc_u32_e32 v3, s24, v3\n"
                    "L1:\n"
                    "v_mbcnt_lo_u32_b32 v0, -1, 0\n"
                    "v_mbcnt_hi_u32_b32 v0, -1, v0\n",
                kBallot);
}

// The lanes still in the loop are spilled as EXEC before it and as two computed dwords in it. The read of
// VCC as a number leaves a pixel program to the attempt that takes the dwords of masks.
TEST(LaneSlotsByPath, ASlotHoldsHalfOfAMaskOnOnePathAndANumberOnTheOther) {
    expect_pass("v_mov_b32_e32 v3, 0\n"
                "v_and_b32_e32 v4, 3, v0\n"
                "v_cmp_gt_u32_e32 vcc, 37, v0\n"
                "v_mov_b32_e32 v5, vcc_lo\n"
                "s_mov_b64 s[16:17], exec\n"
                "v_writelane_b32 v2, exec_hi, 5\n"
                "v_writelane_b32 v2, exec_lo, 4\n"
                "s_mov_b32 s20, 0\n"
                "L0:\n"
                "s_add_i32 s20, s20, 1\n"
                "v_add_nc_u32_e32 v3, v5, v3\n"
                "s_cmp_eq_u32 s20, 2\n"
                "s_cbranch_scc1 L1\n"
                "v_add_nc_u32_e32 v3, 1, v3\n"
                "L1:\n"
                "v_cmp_gt_u32_e64 s[22:23], s20, v4\n"
                "v_readlane_b32 s14, v2, 4\n"
                "v_readlane_b32 s15, v2, 5\n"
                "s_andn2_b64 s[14:15], s[14:15], s[22:23]\n"
                "v_writelane_b32 v2, s15, 5\n"
                "v_writelane_b32 v2, s14, 4\n"
                "s_cbranch_scc1 L0\n"
                "v_add_nc_u32_e32 v3, s14, v3\n",
                kMaskWords);
}

// A path without the spill leaves the VGPR's own word in that lane, which the slot's variable does not
// have. Neither does it have what a lane chosen at run time wrote. Refused, or right.
TEST(LaneSlotsByPath, ASlotThatOnlySomePathsWroteIsNotTakenForAWord) {
    for (const bool takes_it : {false, true})
        for (const bool dynamic : {false, true}) {
            std::string error;
            const auto program =
                parse("v_mov_b32_e32 v3, 9\n" + kTest + "s_mov_b32 s21, 5\n" +
                          (takes_it ? "s_cbranch_scc1 L0\n" : "s_cbranch_scc0 L0\n") +
                          "v_writelane_b32 v0, 61, 5\n"
                          "s_branch L1\n"
                          "L0:\n" +
                          (dynamic ? "v_writelane_b32 v0, 41, s21\n" : "") +
                          "L1:\n"
                          "v_readlane_b32 s24, v0, 5\n"
                          "v_add_nc_u32_e32 v3, s24, v3\n"
                          "v_mbcnt_lo_u32_b32 v0, -1, 0\n"
                          "v_mbcnt_hi_u32_b32 v0, -1, v0\n",
                      error);
            if (!program) {
                ADD_FAILURE() << error;
                return;
            }
            for (const Target target : kWave64Targets) {
                const Outcome result = Harness{}.run(*program, target);
                EXPECT_FALSE(is_failure(result.verdict)) << name(target) << ": " << result.detail;
                EXPECT_NE(name(result.verdict), name(Verdict::NoAnswer)) << result.detail;
            }
        }
}
