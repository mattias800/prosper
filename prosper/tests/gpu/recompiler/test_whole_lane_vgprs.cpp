// v_writelane_b32 changes one lane; every other lane keeps its word. Each program runs on every
// target and is compared with the reference model of a 64-lane wave (tools/shader_fuzz).
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"

#include "gpu/recompiler/rdna2_decode.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <initializer_list>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace prosper::shader_fuzz;
using Registers = std::set<int>;

Program read(const char* text) {
    std::string error;
    auto program = parse(text, error);
    EXPECT_TRUE(program) << error;
    return program.value_or(Program{});
}

struct Case {
    const char* name;
    const char* text;
    bool portable_refuses = false;
};

class WholeLaneVgprs : public testing::TestWithParam<Case> {};

Registers found(const char* text, const Registers& at_end = {}) {
    const auto code = encode(read(text));
    if (!code) {
        ADD_FAILURE() << "not a program: " << text;
        return {};
    }
    std::vector<prosper::gpu::Rdna2Inst> ins;
    prosper::gpu::rdna2_walk(code->data(), code->size(), ins);
    return prosper::gpu::find_whole_lane_vgprs(ins, 64, at_end);
}
}   // namespace

TEST_P(WholeLaneVgprs, EveryLaneReadsWhatHardwareLeaves) {
    const Program body = read(GetParam().text);
    for (Target target : kWave64Targets) {
        const Outcome out = Harness{}.run(body, target);
        const bool refuses = GetParam().portable_refuses && target == Target::Compute0;
        EXPECT_EQ(name(out.verdict), name(refuses ? Verdict::Refused : Verdict::Pass))
            << name(target) << ": " << out.detail;
    }
}

INSTANTIATE_TEST_SUITE_P(
    Programs, WholeLaneVgprs,
    testing::Values(Case{"stored", "v_add_nc_u32_e32 v3, 22, v0\n"
                                   "s_mov_b32 s23, 41\n"
                                   "v_writelane_b32 v3, s23, 18\n"},
                    Case{"an_operand", "v_add_nc_u32_e32 v2, 22, v0\n"
                                       "s_mov_b32 s23, 41\n"
                                       "v_writelane_b32 v2, s23, 63\n"
                                       "v_add_nc_u32_e32 v3, 5, v2\n"},
                    Case{"two_lanes_and_read_back", "v_add_nc_u32_e32 v2, 22, v0\n"
                                                    "s_mov_b32 s23, 41\n"
                                                    "v_writelane_b32 v2, s23, 7\n"
                                                    "v_writelane_b32 v2, 9, 40\n"
                                                    "v_readlane_b32 s24, v2, 7\n"
                                                    "v_add_nc_u32_e32 v3, s24, v2\n"},
        // Hardware writes the lane although EXEC has it switched off.
                    Case{"exec_is_ignored", "v_add_nc_u32_e32 v3, 22, v0\n"
                                            "s_mov_b64 s[18:19], exec\n"
                                            "v_cmp_gt_u32_e64 s[16:17], 8, v0\n"
                                            "s_and_b64 exec, exec, s[16:17]\n"
                                            "v_writelane_b32 v3, 41, 18\n"
                                            "s_mov_b64 exec, s[18:19]\n"},
        // The write after the spill reaches only half of the lanes.
                    Case{"partly_overwritten", "v_add_nc_u32_e32 v3, 22, v0\n"
                                               "v_writelane_b32 v3, 41, 18\n"
                                               "s_mov_b64 s[18:19], exec\n"
                                               "v_cmp_gt_u32_e64 s[16:17], 8, v0\n"
                                               "s_and_b64 exec, exec, s[16:17]\n"
                                               "v_mov_b32_e32 v3, 5\n"
                                               "s_mov_b64 exec, s[18:19]\n"},
                    // Portable compute keeps a lane mask without the number of its halves.
                    Case{"half_of_a_lane_mask",
                         "v_add_nc_u32_e32 v3, 22, v0\n"
                         "v_cmp_ne_u32_e64 s[18:19], 58, v0\n"
                         "v_writelane_b32 v3, s18, 54\n",
                         true},
                    Case{"in_one_arm", "v_add_nc_u32_e32 v3, 22, v0\n"
                                       "s_mov_b32 s20, 1\n"
                                       "s_cmp_eq_u32 s20, 3\n"
                                       "s_cbranch_scc1 L0\n"
                                       "v_writelane_b32 v3, 41, 18\n"
                                       "L0:\n"},
                    // The other half of the wave writes one lane, and it is not one of its own.
                    Case{"in_the_other_half_of_a_partition",
                         "v_mov_b32_e32 v3, 9\n"
                         "s_mov_b64 s[18:19], exec\n"
                         "v_cmp_gt_u32_e64 s[16:17], 8, v0\n"
                         "s_and_b64 exec, s[18:19], s[16:17]\n"
                         "v_mov_b32_e32 v3, 1\n"
                         "s_andn2_b64 exec, s[18:19], s[16:17]\n"
                         "v_writelane_b32 v3, 41, 5\n"
                         "s_mov_b64 exec, s[18:19]\n"},
                    Case{"in_a_loop", "v_add_nc_u32_e32 v3, 22, v0\n"
                                      "s_mov_b32 s20, 0\n"
                                      "L0:\n"
                                      "s_add_i32 s20, s20, 1\n"
                                      "v_writelane_b32 v3, s20, 18\n"
                                      "s_cmp_lt_u32 s20, 3\n"
                                      "s_cbranch_scc1 L0\n"}),
    [](const auto& test) { return std::string(test.param.name); });

TEST(WholeLaneVgprFacts, ASpillReadBackByItsLaneKeepsNoWord) {
    EXPECT_EQ(found("v_writelane_b32 v2, 9, 40\n"
                    "v_readlane_b32 s24, v2, 40\n"
                    "v_mov_b32_e32 v3, s24\n"),
              Registers{});
}

TEST(WholeLaneVgprFacts, ALaneNoSpillNamesIsAWordOfTheRegister) {
    EXPECT_EQ(found("v_writelane_b32 v2, 9, 40\n"
                    "v_readlane_b32 s24, v2, 41\n"),
              Registers{2});
}

TEST(WholeLaneVgprFacts, AnOrdinaryWriteEndsTheWordForTheLanesItCovers) {
    const char* const spill = "v_writelane_b32 v2, 9, 40\n";
    const char* const write = "v_mov_b32_e32 v2, 5\n";
    const char* const read = "v_mov_b32_e32 v3, v2\n";
    const char* const narrow = "s_and_saveexec_b64 s[20:21], vcc\n";
    const char* const restore = "s_mov_b64 exec, s[20:21]\n";
    const auto facts = [](std::initializer_list<const char*> lines) {
        std::string text;
        for (const char* line : lines) text += line;
        return found(text.c_str());
    };
    EXPECT_EQ(facts({spill, write, read}), Registers{});
    EXPECT_EQ(facts({spill, narrow, write, read}), Registers{});
    EXPECT_EQ(facts({narrow, spill, write, restore, read}), Registers{2});
    // A lane read by number may be one the write left out.
    EXPECT_EQ(facts({spill, narrow, write, "v_readlane_b32 s24, v2, 41\n"}), Registers{2});
    EXPECT_EQ(facts({spill, write, "v_readlane_b32 s24, v2, 41\n"}), Registers{});
}

TEST(WholeLaneVgprFacts, TheNextTripOfALoopHasOtherLanes) {
    // v2 is written and read under one EXEC value, but the read comes a trip later.
    EXPECT_EQ(found("L0:\n"
                    "v_cmpx_gt_u32_e32 5, v0\n"
                    "v_mov_b32_e32 v3, v2\n"
                    "v_writelane_b32 v2, 9, 40\n"
                    "v_mov_b32_e32 v2, 5\n"
                    "s_cbranch_scc1 L0\n"),
              Registers{2});
}

TEST(WholeLaneVgprFacts, TheShellsOwnReadCounts) {
    EXPECT_EQ(found("v_writelane_b32 v2, 9, 40\n"), Registers{});
    EXPECT_EQ(found("v_writelane_b32 v2, 9, 40\n", {2}), Registers{2});
}

TEST(WholeLaneVgprFacts, ABackEdgeReachesAnEarlierRead) {
    EXPECT_EQ(found("L0:\n"
                    "v_mov_b32_e32 v3, v2\n"
                    "v_writelane_b32 v2, 9, 40\n"
                    "s_cbranch_scc1 L0\n"),
              Registers{2});
}

TEST(WholeLaneVgprFacts, AnImageAddressIsAsLongAsItsDimension) {
    // v_writelane_b32 v5, 41, 40, then an image instruction with its address from `first` on.
    const auto facts = [](uint32_t image, uint32_t first) {
        const std::vector<uint32_t> code{0xd7610005u, 0x000150a9u, image, 0x00000a00u | first,
                                         0xbf810000u};
        std::vector<prosper::gpu::Rdna2Inst> ins;
        prosper::gpu::rdna2_walk(code.data(), code.size(), ins);
        return prosper::gpu::find_whole_lane_vgprs(ins, 64);
    };
    constexpr uint32_t load_2d = 0xf0000f08u, store_3d = 0xf0200f10u, store_mip_3d = 0xf0240f10u;
    EXPECT_EQ(facts(load_2d, 3), Registers{});
    EXPECT_EQ(facts(load_2d, 4), Registers{5});
    EXPECT_EQ(facts(store_3d, 2), Registers{});
    EXPECT_EQ(facts(store_3d, 3), Registers{5});
    EXPECT_EQ(facts(store_mip_3d, 2), Registers{5}) << "the level follows the texel";
}
