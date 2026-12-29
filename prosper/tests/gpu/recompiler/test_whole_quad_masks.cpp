// s_wqm_b64 turns on every lane of a quad that has a lane on. Each program is compared with the model
// of a 64-lane wave (tools/shader_fuzz): a pixel module asks its quad, native compute its wave, and
// portable compute exchanges the lanes in the dispatcher's common phase.
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {
using namespace prosper::shader_fuzz;

Program read(const char* text) {
    std::string error;
    auto program = parse(text, error);
    EXPECT_TRUE(program) << error;
    return program.value_or(Program{});
}

struct Case {
    const char* name;
    const char* text;
    bool only_portable = false;   // the SCC of a mask has no lowering elsewhere
};
class WholeQuadMasks : public testing::TestWithParam<Case> {};
}   // namespace

TEST_P(WholeQuadMasks, EveryLaneOfAQuadThatHasOneIsOn) {
    const Program body = read(GetParam().text);
    for (Target target : kTargets) {
        const Outcome out = Harness{}.run(body, target);
        const bool refuses = GetParam().only_portable && target != Target::Compute0;
        EXPECT_EQ(name(out.verdict), name(refuses ? Verdict::Refused : Verdict::Pass))
            << name(target) << ": " << out.detail;
    }
}

INSTANTIATE_TEST_SUITE_P(
    Programs, WholeQuadMasks,
    testing::Values(Case{"as_a_select", "v_mov_b32_e32 v1, 1\n"
                                        "v_cmp_le_u32_e64 s[16:17], 23, v0\n"
                                        "s_wqm_b64 vcc, s[16:17]\n"
                                        "v_cndmask_b32_e32 v3, 0, v1, vcc\n"},
                    Case{"one_lane_of_each_half", "v_mov_b32_e32 v1, 1\n"
                                                  "v_and_b32_e32 v2, 31, v0\n"
                                                  "v_cmp_eq_u32_e64 s[16:17], 30, v2\n"
                                                  "s_wqm_b64 s[18:19], s[16:17]\n"
                                                  "v_cndmask_b32_e64 v3, 0, v1, s[18:19]\n"},
                    // An alpha test: the neighbours of a live pixel go on, and only it exports.
                    Case{"the_kill_mask_of_a_pixel", "v_mov_b32_e32 v3, 7\n"
                                                     "v_mov_b32_e32 v4, 0\n"
                                                     "s_mov_b64 s[18:19], exec\n"
                                                     "v_cmp_le_u32_e64 s[16:17], 23, v0\n"
                                                     "s_and_b64 s[14:15], s[18:19], s[16:17]\n"
                                                     "s_wqm_b64 exec, s[14:15]\n"
                                                     "v_add_nc_u32_e32 v4, 5, v0\n"
                                                     "s_mov_b64 exec, s[14:15]\n"
                                                     "v_mov_b32_e32 v3, v4\n"
                                                     "s_mov_b64 exec, s[18:19]\n"
                                                     "v_xor_b32_e32 v3, v3, v4\n"},
                    // Killed twice: what the first quads wrote is there for the fewer of the second.
                    Case{"a_pixel_that_is_killed_twice", "v_mov_b32_e32 v3, 7\n"
                                                         "v_mov_b32_e32 v4, 0\n"
                                                         "s_mov_b64 s[18:19], exec\n"
                                                         "v_cmp_le_u32_e64 s[16:17], 23, v0\n"
                                                         "s_and_b64 s[14:15], s[18:19], s[16:17]\n"
                                                         "s_wqm_b64 exec, s[14:15]\n"
                                                         "v_add_nc_u32_e32 v5, 5, v0\n"
                                                         "v_cmp_gt_u32_e64 s[16:17], 50, v0\n"
                                                         "s_and_b64 s[14:15], s[14:15], s[16:17]\n"
                                                         "s_wqm_b64 exec, s[14:15]\n"
                                                         "v_cmp_lt_u32_e64 s[16:17], 40, v5\n"
                                                         "v_cndmask_b32_e64 v4, 1, 2, s[16:17]\n"
                                                         "s_mov_b64 exec, s[14:15]\n"
                                                         "v_mov_b32_e32 v3, v4\n"
                                                         "s_mov_b64 exec, s[18:19]\n"
                                                         "v_xor_b32_e32 v3, v3, v4\n"},
                    Case{"every_lane_on", "s_wqm_b64 s[16:17], exec\n"
                                          "v_mov_b32_e32 v1, 1\n"
                                          "v_cndmask_b32_e64 v3, 0, v1, s[16:17]\n"},
                    Case{"in_a_loop_with_its_scc", "v_mov_b32_e32 v3, 0\n"
                                                   "s_mov_b32 s20, 0\n"
                                                   "L0:\n"
                                                   "v_cmp_eq_u32_e64 s[16:17], s20, v0\n"
                                                   "s_wqm_b64 s[18:19], s[16:17]\n"
                                                   "v_cndmask_b32_e64 v4, 0, 1, s[18:19]\n"
                                                   "v_add_nc_u32_e32 v3, v3, v4\n"
                                                   "s_add_i32 s20, s20, 5\n"
                                                   "s_cmp_lt_u32 s20, 60\n"
                                                   "s_cbranch_scc1 L0\n"},
                    Case{"no_lane_leaves_scc_clear",
                         "s_mov_b32 s22, 5\n"
                         "v_cmp_gt_u32_e64 s[16:17], 0, v0\n"
                         "s_wqm_b64 s[18:19], s[16:17]\n"
                         "s_cselect_b32 s22, 3, 4\n"
                         "v_mov_b32_e32 v3, s22\n",
                         true}),
    [](const auto& test) { return std::string(test.param.name); });

TEST(WholeQuadMaskRelations, TheMaskLiesWithinItsQuadsAndThoseWithinTheEntryMask) {
    using namespace prosper::gpu;
    const auto code = encode(read("s_mov_b64 s[18:19], exec\n"
                                  "s_and_b64 exec, exec, s[16:17]\n"
                                  "s_wqm_b64 exec, exec\n"
                                  "s_wqm_b64 exec, exec\n"));
    if (!code) FAIL() << "not a program";
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code->data(), code->size(), ins);
    const auto values = ir::cfg::build_exec_values(ir::cfg::build_guest_cfg(ins, {}), ins);
    const uint32_t entry = values.exec_before[1], mask = values.exec_after[1],
                   quads = values.exec_after[2];
    EXPECT_NE(values.representative(quads), values.representative(mask));
    EXPECT_TRUE(values.within(mask, quads));
    EXPECT_TRUE(values.within(quads, entry));
    EXPECT_FALSE(values.within(quads, mask));
    EXPECT_FALSE(values.within(entry, quads));
    EXPECT_EQ(values.representative(values.exec_after[3]), values.representative(quads))
        << "whole quads stay as they are";
}

TEST(WholeQuadMaskRelations, TheQuadsOfANarrowerMaskLieWithinThoseOfTheWiderOne) {
    using namespace prosper::gpu;
    const auto code = encode(read("s_and_b64 s[14:15], exec, s[16:17]\n"
                                  "s_wqm_b64 exec, s[14:15]\n"
                                  "s_and_b64 s[20:21], s[14:15], s[18:19]\n"
                                  "s_wqm_b64 exec, s[20:21]\n"
                                  "s_wqm_b64 exec, s[18:19]\n"));
    if (!code) FAIL() << "not a program";
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code->data(), code->size(), ins);
    const auto values = ir::cfg::build_exec_values(ir::cfg::build_guest_cfg(ins, {}), ins,
                                                   {.ancestor_relations = true});
    const uint32_t first = values.exec_after[1], second = values.exec_after[3],
                   unrelated = values.exec_after[4];
    EXPECT_TRUE(values.within(second, first));
    EXPECT_FALSE(values.within(first, second));
    EXPECT_FALSE(values.within(unrelated, first));
}
