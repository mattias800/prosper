// The SCC that a program reads after a counted loop is the one its exit branch tested. What the
// body left in SCC on its last pass belongs to that pass.
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "fixtures/compute_runner.h"

#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

using namespace prosper::gpu;

namespace {
constexpr uint32_t kLanes = 64;
constexpr uint32_t kExitOnFalse = 0xbf840003u, kExitOnTrue = 0xbf850003u;   // s_cbranch_scc0/1 6
constexpr uint32_t kLess = 0xbf0a8214u, kNotLess = 0xbf098214u;   // s_cmp_lt_u32/ge_u32 s20, 2
constexpr uint32_t kSetScc = 0xbf068080u, kClearScc = 0xbf078080u;   // s_cmp_eq_u32/lg_u32 0, 0

// 1 when SCC is set behind the loop, 2 when it is clear.
std::vector<uint32_t> program(uint32_t first, uint32_t test, uint32_t exit, uint32_t body_scc) {
    return {
        first,   // 0 s20 = the first counter value
        test,   // 1 loop:
        exit,   // 2
        0x80148114u,   // 3 s_add_u32 s20, s20, 1
        body_scc,   // 4
        0xbf82fffbu,   // 5 s_branch 1
        0x85048281u,   // 6 s_cselect_b32 s4, 1, 2
        0x7e060c04u,   // 7 v_cvt_f32_u32 v3, s4
        0xbf810000u,   // 8
    };
}

// The same behind a loop that tests at its end: s20 counts to two.
std::vector<uint32_t> bottom_tested(uint32_t test, uint32_t back) {
    return {
        0xbe940380u,   // 0 s20 = 0
        0x80148114u,   // 1 loop: s_add_u32 s20, s20, 1
        test,   // 2
        back,   // 3
        0x85048281u,   // 4 s_cselect_b32 s4, 1, 2
        0x7e060c04u,   // 5 v_cvt_f32_u32 v3, s4
        0xbf810000u,   // 6
    };
}

std::vector<float> run(const std::vector<uint32_t>& code) {
    const auto module = recompile_valu(code.data(), code.size(), 1, 3);
    EXPECT_FALSE(module.empty());
    return prosper::test::run_compute(module, std::vector<float>(kLanes), kLanes);
}
}   // namespace

TEST(CountedLoopExitScc, IsTheValueTheExitBranchTested) {
    constexpr uint32_t kFromZero = 0xbe940380u, kFromTwo = 0xbe940382u;   // two passes, or none
    for (const uint32_t first : {kFromZero, kFromTwo})
        for (const bool exit_on_true : {false, true}) {
            SCOPED_TRACE(first);
            SCOPED_TRACE(exit_on_true);
            const auto code = exit_on_true ? program(first, kNotLess, kExitOnTrue, kClearScc)
                                           : program(first, kLess, kExitOnFalse, kSetScc);
            std::vector<Rdna2Inst> ins;
            rdna2_walk(code.data(), code.size(), ins);
            ASSERT_TRUE(detect_counted_loop(ins).found);
            const auto got = run(code);
            if (got.empty()) GTEST_SKIP() << "no Vulkan compute device";
            EXPECT_EQ(got, std::vector<float>(kLanes, exit_on_true ? 1.0f : 2.0f));
        }
}

TEST(CountedLoopExitScc, IsTheValueABottomTestLeft) {
    const uint32_t back_on_true = 0xbf85fffdu, back_on_false = 0xbf84fffdu;   // s_cbranch_scc1/0 1
    const auto cleared = run(bottom_tested(kLess, back_on_true));
    if (cleared.empty()) GTEST_SKIP() << "no Vulkan compute device";
    EXPECT_EQ(cleared, std::vector<float>(kLanes, 2.0f));
    EXPECT_EQ(run(bottom_tested(kNotLess, back_on_false)), std::vector<float>(kLanes, 1.0f));
}
