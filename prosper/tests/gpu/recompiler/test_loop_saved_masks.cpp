// A bottom-tested loop saves EXEC in its body and leaves the save behind. The block that tests the loop
// is the only way out, so the mask it holds is the one the code after the loop finds. Ninja Gaiden 4's
// largest pixel program (0x40c0bb8e00) copies such a save to VCC and closes an EXEC scope with it.
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {
using namespace prosper::shader_fuzz;

void expect_pass(const std::string& text) {
    std::string error;
    const auto program = parse(text, error);
    if (!program) {
        ADD_FAILURE() << error;
        return;
    }
    for (const Target target : kWave64Targets) {
        const Outcome result = Harness{}.run(*program, target);
        EXPECT_EQ(name(result.verdict), name(Verdict::Pass))
            << name(target) << ": " << result.detail << "\n"
            << text;
    }
    // The mask keeps the program out of the dispatcher, which keeps every register in a variable.
    const Words module = Harness{}.run(*program, Target::Pixel64).module;
    ASSERT_FALSE(module.empty());
    size_t loads = 0;
    for (size_t at = 5; at < module.size() && module[at] >> 16; at += module[at] >> 16)
        loads += (module[at] & 0xffffu) == 61;   // OpLoad
    EXPECT_LT(loads, 10u) << text;
}

// Each pass turns lanes off and brings them back. The loop inside keeps the outer one from being
// counted as a whole.
std::string loop(const std::string& before, const std::string& after) {
    return "v_mov_b32_e32 v3, 0\n" + before +
           "s_mov_b32 s20, 0\n"
           "L0:\n"
           "s_mov_b64 s[32:33], exec\n"
           "v_and_b32_e32 v4, 3, v0\n"
           "v_cmpx_ne_u32_e32 0, v4\n"
           "s_cbranch_execz L2\n"
           "L1:\n"
           "v_add_nc_u32_e32 v3, 1, v3\n"
           "v_add_nc_u32_e32 v4, -1, v4\n"
           "v_cmpx_ne_u32_e32 0, v4\n"
           "s_cbranch_execnz L1\n"
           "L2:\n"
           "s_mov_b64 exec, s[32:33]\n"
           "s_add_i32 s20, s20, 1\n"
           "s_cmp_lt_u32 s20, 2\n"
           "s_cbranch_scc1 L0\n" +
           after;
}
}   // namespace

TEST(LoopSavedMasks, TheSaveIsStillAMaskAfterTheLoop) {
    // Lanes that were off on entry stay off behind the scope.
    expect_pass(loop("s_mov_b64 s[40:41], exec\nv_cmpx_gt_u32_e32 50, v0\n",
                     "v_cmpx_gt_u32_e32 20, v0\n"
                     "v_add_nc_u32_e32 v3, 16, v3\n"
                     "s_mov_b64 vcc, s[32:33]\n"
                     "s_mov_b64 exec, vcc\n"
                     "v_add_nc_u32_e32 v3, 32, v3\n"
                     "s_mov_b64 exec, s[40:41]\n"));
}

// The scope that the save closes is skipped by a branch where no lane enters it.
TEST(LoopSavedMasks, TheSaveClosesABranchAroundAScope) {
    expect_pass(loop("s_mov_b32 s32, 5\ns_mov_b32 s33, 6\nv_add_nc_u32_e32 v3, s32, v3\n"
                     "v_add_nc_u32_e32 v3, s33, v3\ns_mov_b64 s[40:41], exec\n"
                     "v_cmpx_gt_u32_e32 50, v0\n",
                     "v_cmpx_gt_u32_e32 20, v0\n"
                     "s_mov_b64 vcc, s[32:33]\n"
                     "s_cbranch_execz L5\n"
                     "v_add_nc_u32_e32 v3, 16, v3\n"
                     "s_mov_b64 exec, vcc\n"
                     "s_branch L6\n"
                     "L5:\n"
                     "s_mov_b64 exec, s[32:33]\n"
                     "v_add_nc_u32_e32 v3, 32, v3\n"
                     "L6:\n"
                     "v_add_nc_u32_e32 v3, 8, v3\n"
                     "s_mov_b64 exec, s[40:41]\n"));
}

TEST(LoopSavedMasks, APairThatHeldNumbersBeforeTheLoopHoldsTheMask) {
    expect_pass(loop("s_mov_b32 s32, 5\ns_mov_b32 s33, 6\nv_add_nc_u32_e32 v3, s32, v3\n"
                     "v_add_nc_u32_e32 v3, s33, v3\ns_mov_b64 s[40:41], exec\n"
                     "v_cmpx_gt_u32_e32 50, v0\n",
                     "s_mov_b64 vcc, s[32:33]\n"
                     "v_cndmask_b32_e32 v3, 0, v3, vcc\n"
                     "s_mov_b64 exec, s[40:41]\n"));
}
