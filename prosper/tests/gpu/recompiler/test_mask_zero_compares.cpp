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
