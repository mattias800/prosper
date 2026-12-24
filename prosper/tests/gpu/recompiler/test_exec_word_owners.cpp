// A vector word written under a narrowed EXEC is known in those lanes only: its owner. A scalar word
// read out of such lanes is known while one of them runs. These are the rules that say a later EXEC
// still lies within the owner, or that a join keeps one.
// The programs go through the check against a 64-lane wave (tools/shader_fuzz).
#include "gpu/recompiler/rdna2_scalar_exec_scopes.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <string>

namespace {
using namespace prosper::gpu;
namespace fuzz = prosper::shader_fuzz;

struct Case {
    const char* name;
    std::string text;
};

// v4 is written in lanes 5.., v5 in lanes ..39; then EXEC is `exec`.
std::string two_owners(const char* exec, const char* compare) {
    return std::string("v_mov_b32_e32 v3, 0\n"
                       "v_cmp_le_u32_e64 s[4:5], 5, v0\n"
                       "v_cmp_gt_u32_e64 s[6:7], 40, v0\n"
                       "s_mov_b64 s[8:9], exec\n"
                       "s_mov_b64 exec, s[4:5]\n"
                       "v_mov_b32_e32 v4, 1\n"
                       "s_mov_b64 exec, s[6:7]\n"
                       "v_mov_b32_e32 v5, 2\n") +
           exec + compare +
           "v_cndmask_b32_e64 v3, 8, 9, s[10:11]\n"
           "s_mov_b64 exec, s[8:9]\n";
}

class ExecWordOwners : public testing::TestWithParam<Case> {};

// Two edges of a join that hold s13, and the state behind it. EXEC values: 10 is the word's owner,
// 20 lies within it, 30 does not.
struct Join {
    RegState edge, merged;
    ScalarScopeJoin join;
    explicit Join(uint32_t exec) {
        edge.exec = 10;
        edge.sreg[13] = 100;
        edge.sreg_merge_placeholder.insert(13);
        scope_scalar_to_exec(edge, 13);
        merged.exec = exec;
        merged.exec_subset_of[20] = 10;
        merged.sreg[13] = 101;
        merged.sreg_merge_placeholder.insert(13);
    }
    bool known() {
        publish_scalar_scope_join(merged, join);
        return current_scalar_exec_scope(merged, 13) != nullptr;
    }
};
}   // namespace

TEST_P(ExecWordOwners, AReaderWithinEveryOwnerSeesTheWord) {
    std::string error;
    const auto body = fuzz::parse(GetParam().text, error);
    if (!body) FAIL() << error;
    const fuzz::Outcome out = fuzz::Harness{}.run(*body, fuzz::Target::Pixel64);
    EXPECT_EQ(name(out.verdict), name(fuzz::Verdict::Pass)) << out.detail;
}

INSTANTIATE_TEST_SUITE_P(
    Programs, ExecWordOwners,
    testing::Values(
        // The AND lies within the mask that was not EXEC before, too.
        Case{"and_within_its_other_operand",
             two_owners("s_and_b64 exec, exec, s[4:5]\n", "v_cmp_eq_u32_e64 s[10:11], 1, v4\n")},
        // Each operand has an owner of its own, and neither owner holds the other.
        Case{"operands_of_two_owners",
             two_owners("s_and_b64 exec, exec, s[4:5]\n", "v_cmp_eq_u32_e64 s[10:11], v4, v5\n")},
        // A detour through all lanes and back, inside a loop whose EXEC only shrinks.
        Case{"loop_with_a_whole_wave_detour", "v_mov_b32_e32 v3, 0\n"
                                              "v_and_b32_e32 v5, 3, v0\n"
                                              "v_cmp_le_u32_e64 s[4:5], 5, v0\n"
                                              "s_and_saveexec_b64 s[8:9], s[4:5]\n"
                                              "s_cbranch_execz L9\n"
                                              "v_mov_b32_e32 v4, 1\n"
                                              "v_mov_b32_e32 v6, 0\n"
                                              "L1:\n"
                                              "s_orn2_saveexec_b64 s[16:17], exec\n"
                                              "v_mov_b32_e32 v7, 0\n"
                                              "s_mov_b64 exec, s[16:17]\n"
                                              "v_add_nc_u32_e32 v4, v4, v5\n"
                                              "v_add_nc_u32_e32 v6, 1, v6\n"
                                              "v_cmp_gt_u32_e64 s[10:11], 3, v6\n"
                                              "s_and_b64 exec, exec, s[10:11]\n"
                                              "s_cbranch_execnz L1\n"
                                              "s_mov_b64 exec, s[4:5]\n"
                                              "v_mov_b32_e32 v3, v4\n"
                                              "L9:\n"
                                              "s_mov_b64 exec, s[8:9]\n"}),
    [](const auto& test) { return std::string(test.param.name); });

TEST(ExecWordOwners, ALoopThatLeavesExecAloneHasOneMask) {
    RegState rs;
    record_exec_equal(rs, 20, 10);   // 20 is the header's phi of the entry value 10
    EXPECT_TRUE(exec_within(rs, 20, 10));
    EXPECT_TRUE(exec_within(rs, 10, 20));
    EXPECT_FALSE(exec_within(rs, 30, 10));
    EXPECT_FALSE(exec_within(rs, 10, 30));
}

TEST(ScalarScopeJoins, AWordOfOneArmIsKnownWithinItsOwner) {
    for (const uint32_t exec : {10u, 20u, 30u}) {
        Join j(exec);
        ASSERT_TRUE(add_scalar_scope_edge(j.edge, 13, true, j.join));
        ASSERT_TRUE(add_scalar_scope_edge(j.edge, 13, false, j.join)) << "the other arm knows it";
        EXPECT_EQ(j.known(), exec != 30) << exec;
    }
}

TEST(ScalarScopeJoins, AnArmThatKnowsNothingEndsTheScope) {
    Join j(20);
    j.edge.sreg_exec_scopes.clear();
    EXPECT_FALSE(add_scalar_scope_edge(j.edge, 13, true, j.join));
}

TEST(ScalarScopeJoins, TheLoopAssumptionsOfBothArmsAreOwed) {
    Join j(20);
    ASSERT_TRUE(add_scalar_scope_edge(j.edge, 13, true, j.join));
    const uint64_t root = blanket_root(7, 13);
    j.edge.sreg_exec_scopes.clear();
    j.edge.sreg_loop_blanket[13] = {root};
    ASSERT_TRUE(add_scalar_scope_edge(j.edge, 13, true, j.join)) << "rests on the loop alone";
    ASSERT_TRUE(j.known());
    EXPECT_TRUE(current_scalar_exec_scope(j.merged, 13)->scoped_blanket_roots.contains(root));
}
