// A branch asks what an earlier branch on the way has answered already.
#include "gpu/recompiler/decided_branches.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <vector>

namespace {
constexpr uint32_t kEnd = 0xbf810000u, kNop = 0xbf800000u;
constexpr uint32_t kS4IsZero = 0xbf068004u;   // s_cmp_eq_u32 s4, 0
constexpr uint32_t kZeroIsS4 = 0xbf060480u;   // s_cmp_eq_u32 0, s4
constexpr uint32_t kS4IsNotZero = 0xbf078004u;   // s_cmp_lg_u32 s4, 0
constexpr uint32_t kSetS4 = 0xbe840305u;   // s_mov_b32 s4, s5
constexpr uint32_t scc0(uint16_t skip) {
    return 0xbf840000u | skip;
}
constexpr uint32_t scc1(uint16_t skip) {
    return 0xbf850000u | skip;
}
constexpr uint32_t branch(uint16_t skip) {
    return 0xbf820000u | skip;
}

// The words that change, by position.
std::map<uint32_t, uint32_t> decided(const std::vector<uint32_t>& code) {
    const auto out = prosper::gpu::with_decided_branches(code.data(), code.size());
    std::map<uint32_t, uint32_t> changed;
    EXPECT_TRUE(out.empty() || out.size() == code.size());
    for (uint32_t i = 0; i < out.size(); ++i)
        if (out[i] != code[i]) changed.emplace(i, out[i]);
    return changed;
}
using Changed = std::map<uint32_t, uint32_t>;
}   // namespace

TEST(DecidedBranches, TheSameQuestionHasTheSameAnswer) {
    // 1 falls through only where s4 is 0; 3 asks again, in three spellings.
    EXPECT_EQ(decided({kS4IsZero, scc0(3), kS4IsZero, scc0(1), kNop, kEnd}), (Changed{{3, kNop}}));
    EXPECT_EQ(decided({kS4IsZero, scc0(3), kZeroIsS4, scc1(1), kNop, kEnd}),
              (Changed{{3, branch(1)}}));
    EXPECT_EQ(decided({kS4IsZero, scc0(3), kS4IsNotZero, scc1(1), kNop, kEnd}),
              (Changed{{3, kNop}}));
}

TEST(DecidedBranches, ANewWordIsANewQuestion) {
    EXPECT_EQ(decided({kS4IsZero, scc0(4), kSetS4, kS4IsZero, scc0(1), kNop, kEnd}), Changed{});
    // s_load_dwordx2 s[4:5], s[0:1]
    EXPECT_EQ(
        decided({kS4IsZero, scc0(5), 0xf4040100u, 0xfa000000u, kS4IsZero, scc0(1), kNop, kEnd}),
        Changed{});
}

TEST(DecidedBranches, WhereTwoWaysMeetOnlyWhatBothKnowIsKnown) {
    EXPECT_EQ(decided({kS4IsZero, scc0(1), kNop, kS4IsZero, scc0(1), kNop, kEnd}), Changed{});
    // Both ways ask, and go on only where s4 is 0.
    EXPECT_EQ(decided({kS4IsZero, scc0(4), kS4IsZero, scc0(2), kS4IsZero, scc0(0), kEnd}),
              (Changed{{3, kNop}, {5, kNop}}));
}

TEST(DecidedBranches, ALoopThatChangesTheWordAsksEveryTime) {
    // The body sets s4 and goes back to the second compare.
    EXPECT_EQ(decided({kS4IsZero, scc0(4), kS4IsZero, scc0(2), kSetS4, branch(0xfffc), kEnd}),
              Changed{});
    // Without the write the loop never ends, on hardware as here.
    EXPECT_EQ(decided({kS4IsZero, scc0(4), kS4IsZero, scc0(2), kNop, branch(0xfffc), kEnd}),
              (Changed{{3, kNop}}));
}

TEST(DecidedBranches, OrderedQuestions) {
    // s4 < s5, then s5 > s4 and s4 >= s5. The unsigned order is another question.
    EXPECT_EQ(decided({0xbf040504u, scc0(3), 0xbf020405u, scc0(1), kNop, kEnd}),
              (Changed{{3, kNop}}));
    EXPECT_EQ(decided({0xbf040504u, scc0(3), 0xbf030504u, scc0(1), kNop, kEnd}),
              (Changed{{3, branch(1)}}));
    EXPECT_EQ(decided({0xbf040504u, scc0(3), 0xbf0a0504u, scc0(1), kNop, kEnd}), Changed{});
}

TEST(DecidedBranches, ACommonBitIsAskedByAnAnd) {
    // s_and_b32 s6, s4, s5 twice; the first result is not the question.
    EXPECT_EQ(decided({0x87060504u, scc0(3), 0x87060504u, scc0(1), kNop, kEnd}),
              (Changed{{3, kNop}}));
    // s_and_b32 s4, s4, s5 asks of the s4 that it replaces.
    EXPECT_EQ(decided({0x87040504u, scc0(3), 0x87040504u, scc0(1), kNop, kEnd}), Changed{});
}
