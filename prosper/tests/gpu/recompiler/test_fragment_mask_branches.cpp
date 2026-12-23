// An SCC branch on a lane mask in a pixel shader. Only one that leaves the program when no lane
// survives may be dropped; any other is the wave's branch, on an SCC that no lane has. Each program
// goes through the check against a 64-lane wave (tools/shader_fuzz).
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {
using namespace prosper::shader_fuzz;

struct Case {
    const char* name;
    const char* text;
};
class FragmentMaskBranches : public testing::TestWithParam<Case> {};

std::vector<uint32_t> dropped(const std::vector<uint32_t>& code) {
    return prosper::gpu::mask_test_branches_for_test(code.data(), code.size(), /*wave32=*/false);
}
}   // namespace

TEST_P(FragmentMaskBranches, IsRefusedRatherThanDropped) {
    std::string error;
    const auto body = parse(GetParam().text, error);
    ASSERT_TRUE(body) << error;
    const Outcome out = Harness{}.run(*body, Target::Pixel64);
    EXPECT_EQ(name(out.verdict), name(Verdict::Refused)) << out.detail;
    EXPECT_NE(out.detail.find("poisoned SCC at branch"), std::string::npos) << out.detail;
}

INSTANTIATE_TEST_SUITE_P(
    Programs, FragmentMaskBranches,
    testing::Values(Case{"taken_when_a_lane_is_set", "v_mov_b32_e32 v3, 0\n"
                                                     "v_cmp_ne_u32_e32 vcc, 42, v0\n"
                                                     "s_or_b64 vcc, 0, vcc\n"
                                                     "s_cbranch_scc1 L6\n"
                                                     "s_branch L7\n"
                                                     "L6:\n"
                                                     "v_add_nc_u32_e32 v3, 1, v3\n"
                                                     "L7:\n"},
                    Case{"scc1_skips_a_scalar", "s_mov_b32 s22, 5\n"
                                                "v_cmp_ne_u32_e32 vcc, 42, v0\n"
                                                "s_or_b64 vcc, 0, vcc\n"
                                                "s_cbranch_scc1 L6\n"
                                                "s_mov_b32 s22, 1\n"
                                                "L6:\n"
                                                "v_add_nc_u32_e32 v3, s22, v0\n"},
                    Case{"scc0_skips_a_scalar", "s_mov_b32 s22, 5\n"
                                                "v_cmp_gt_u32_e32 vcc, 0, v0\n"
                                                "s_and_b64 s[16:17], exec, vcc\n"
                                                "s_cbranch_scc0 L6\n"
                                                "s_mov_b32 s22, 1\n"
                                                "L6:\n"
                                                "v_add_nc_u32_e32 v3, s22, v0\n"}),
    [](const auto& test) { return std::string(test.param.name); });

TEST(FragmentMaskBranch, OnlyTheOneThatLeavesTheProgramIsDropped) {
    const auto program = [](uint32_t branch, uint32_t at_target) {
        return std::vector<uint32_t>{0x8a906a7e,   // s_andn2_b64 s[16:17], exec, vcc
                                     branch,
                                     0xbefe0410,   // s_mov_b64 exec, s[16:17]
                                     at_target,  0x00000000, 0xbf810000};
    };
    constexpr uint32_t scc0 = 0xbf840001, scc1 = 0xbf850001;
    constexpr uint32_t null_export = 0xf8001890, export_mrt0 = 0xf800180f;
    EXPECT_EQ(dropped(program(scc0, null_export)), std::vector<uint32_t>{1});
    EXPECT_EQ(dropped(program(scc0 + 3, null_export)), std::vector<uint32_t>{1}) << "s_endpgm";
    EXPECT_EQ(dropped(program(scc0 + 9, null_export)), std::vector<uint32_t>{1}) << "past the end";
    EXPECT_EQ(dropped(program(scc1, null_export)), std::vector<uint32_t>{});
    EXPECT_EQ(dropped(program(scc0, export_mrt0)), std::vector<uint32_t>{});
}
