// v_readfirstlane_b32 in a pixel shader gives every lane the first active lane's word. A module whose
// active lanes may disagree there computes with its wave (rdna2_native_fragment_collectives.hpp); one
// whose lanes agree stays as it was. The reference is the model of a 64-lane wave (tools/shader_fuzz).
#include "gpu/recompiler/rdna2_readfirst_route.hpp"
#include "gpu/recompiler/spirv/fragment_reconvergence.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {
using namespace prosper::shader_fuzz;
using prosper::gpu::FragmentReconvergence;
using prosper::gpu::ReadfirstRoute;

struct Case {
    const char* name;
    const char* text;
    std::vector<ReadfirstRoute> routes;
    FragmentReconvergence asks = FragmentReconvergence::Both;
};
class FragmentWaveReadfirst : public testing::TestWithParam<Case> {};
}   // namespace

TEST_P(FragmentWaveReadfirst, GivesEveryLaneTheFirstActiveOnesWord) {
    std::string error;
    const auto body = parse(GetParam().text, error);
    ASSERT_TRUE(body) << error;
    const prosper::gpu::ReadfirstCapture capture;
    const Outcome out = Harness{}.run(*body, Target::Pixel64);
    EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << out.detail;
    EXPECT_EQ(prosper::gpu::fragment_spirv_reconvergence(out.module), GetParam().asks);
    std::vector<ReadfirstRoute> routes;
    for (const auto& site : capture.sites()) routes.push_back(site.route);
    EXPECT_EQ(routes, GetParam().routes);
}

INSTANTIATE_TEST_SUITE_P(Programs, FragmentWaveReadfirst,
                         testing::Values(Case{"every_lane_active",
                                              "v_readfirstlane_b32 s23, v0\n"
                                              "v_mov_b32_e32 v3, s23\n",
                                              {ReadfirstRoute::Wave}},
                                         Case{"only_the_upper_lanes_active",
                                              "v_mov_b32_e32 v3, 1\n"
                                              "s_mov_b64 s[18:19], exec\n"
                                              "v_cmp_lt_u32_e64 s[16:17], 40, v0\n"
                                              "s_and_b64 exec, exec, s[16:17]\n"
                                              "v_readfirstlane_b32 s23, v0\n"
                                              "v_mov_b32_e32 v3, s23\n"
                                              "s_mov_b64 exec, s[18:19]\n",
                                              {ReadfirstRoute::Wave}},
                                         Case{"no_lane_active_reads_lane_0",
                                              "v_add_nc_u32_e32 v2, 7, v0\n"
                                              "s_mov_b64 s[18:19], exec\n"
                                              "s_mov_b64 exec, 0\n"
                                              "v_readfirstlane_b32 s23, v2\n"
                                              "s_mov_b64 exec, s[18:19]\n"
                                              "v_mov_b32_e32 v3, s23\n",
                                              {ReadfirstRoute::Wave}},
                                         Case{"agreeing_lanes_need_no_wave",
                                              "v_mov_b32_e32 v2, 9\n"
                                              "v_readfirstlane_b32 s23, v2\n"
                                              "v_add_nc_u32_e32 v3, s23, v0\n",
                                              {ReadfirstRoute::EqualLanes},
                                              FragmentReconvergence::None}),
                         [](const auto& test) { return std::string(test.param.name); });
