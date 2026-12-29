// V_CMP_{EQ,NE}_U64 of a lane mask with zero, or with EXEC: "is any lane of it set". Every active lane
// gets the answer, whether or not it is itself in the mask, and a lane that EXEC excludes gets a zero.
// Games write the answer to VCC; another destination is refused.
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>

using namespace prosper::shader_fuzz;

TEST(MaskZeroCompares, AskTheWholeWaveUnderANarrowExec) {
    for (const auto target : {Target::Compute0, Target::Compute64, Target::Ballot64})
        for (const char* const lanes : {"0", "5", "60", "64"})   // the first lane of the mask
            for (const char* const active : {"0", "7", "61"})
                for (const char* const compare :
                     {"v_cmp_ne_u64_e64 vcc, 0, s[4:5]", "v_cmp_eq_u64_e64 vcc, 0, s[4:5]",
                      "v_cmp_ne_u64_e64 vcc, s[4:5], 0", "v_cmp_ne_u64_e64 vcc, 0, vcc",
                      "v_cmp_eq_u64_e64 vcc, exec, s[4:5]", "v_cmp_ne_u64_e64 vcc, s[4:5], exec"}) {
                    const std::string text =
                        std::string("v_mov_b32_e32 v3, 0\nv_cmp_le_u32_e64 s[4:5], ") + lanes +
                        ", v0\nv_cmp_le_u32_e32 vcc, " + lanes +
                        ", v0\nv_cmp_le_u32_e64 s[14:15], " + active +
                        ", v0\ns_and_saveexec_b64 s[16:17], s[14:15]\n" + compare +
                        "\nv_cndmask_b32_e64 v3, 1, 2, vcc\ns_mov_b64 exec, s[16:17]\n"
                        "v_cndmask_b32_e64 v4, 4, 8, vcc\nv_or_b32_e32 v3, v3, v4\n";
                    std::string error;
                    const auto body = parse(text, error);
                    if (!body) FAIL() << error;
                    const auto out = Harness{}.run(*body, target);
                    EXPECT_EQ(name(out.verdict), "pass")
                        << name(target) << " " << out.detail << "\n"
                        << text;
                }
}

// How a program asks that all its lanes hold the first lane's value:
//     v_readfirstlane_b32 s8, v5
//     v_cmp_eq_u32_e32    vcc, s8, v5
//     v_cmp_ne_u64_e64    vcc, vcc, s[4:5]     ; s[4:5] is EXEC, saved before an if
// in a pixel program of plain blocks, and in one whose jumps need the dispatcher.
TEST(MaskPairCompares, TellWhetherAPixelProgramsLanesAgree) {
    const std::string jumps = "s_mov_b32 s20, 0\nL7:\nv_cmp_gt_u32_e32 vcc, 9, v0\n"
                              "s_cbranch_vccz L8\nv_add_nc_u32_e32 v3, 1, v3\nL8:\n"
                              "s_add_u32 s20, s20, 1\ns_cmp_lt_u32 s20, 2\ns_cbranch_scc1 L7\n";
    for (const char* const value :
         {"v_mov_b32_e32 v5, 3\n", "v_and_b32_e32 v5, 1, v0\n",
          "v_cmp_eq_u32_e32 vcc, 63, v0\nv_cndmask_b32_e64 v5, 3, 4, vcc\n"})
        for (const char* const active : {"0", "7", "63"})
            for (const char* const opcode : {"v_cmp_ne_u64_e64", "v_cmp_eq_u64_e64"})
                for (const bool through_jumps : {false, true}) {
                    const std::string text =
                        std::string("v_mov_b32_e32 v3, 0\n") + value +
                        "v_cmp_le_u32_e64 s[14:15], " + active +
                        ", v0\ns_and_saveexec_b64 s[16:17], s[14:15]\n"
                        "s_mov_b64 s[4:5], exec\n" +
                        (through_jumps ? jumps : "") +
                        "v_readfirstlane_b32 s8, v5\nv_cmp_eq_u32_e32 vcc, s8, v5\n" + opcode +
                        " vcc, vcc, s[4:5]\nv_cndmask_b32_e64 v4, 16, 32, vcc\n"
                        "v_or_b32_e32 v3, v3, v4\ns_mov_b64 exec, s[16:17]\n";
                    std::string error;
                    const auto body = parse(text, error);
                    ASSERT_TRUE(body) << error;
                    const auto out = Harness{}.run(*body, Target::Pixel64);
                    EXPECT_EQ(name(out.verdict), "pass") << out.detail << "\n" << text;
                }
}
