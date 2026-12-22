// test_ir_word_facts -- IR_CONTROL_FLOW_PLAN step 8b: the lattice laws, the EXEC-confined facts
// at merges, the EXEC-empty edge and the loop fixpoint of ir/analysis (ADR 0038).
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

using namespace prosper::test::word_facts;
using prosper::test::cfg_streams::kEndpgm;
using prosper::test::cfg_streams::kExecnz;
using prosper::test::cfg_streams::kExecz;
using prosper::test::cfg_streams::kNop;
using prosper::test::cfg_streams::kScc1;
using prosper::test::cfg_streams::kVccnz;
using prosper::test::cfg_streams::sopp;

namespace {

constexpr Validity D = Validity::Defined, A = Validity::Arbitrary, H = Validity::Hard;

// Nested, sibling and complementary EXEC values: entry > v0 compare > two arms.
std::vector<uint32_t> nested_program() {
    return {v_cmp(v(0), 0),
            s_and_saveexec(0, kVcc),
            v_cmpx(v(0), 0),
            v_mov(1, 128),
            s_andn2_64(kExec, 0, kExec),
            v_mov(2, 128),
            s_mov64(kExec, 0),
            kEndpgm};
}

std::vector<LaneSet> all_sets(const Program& p) {
    std::vector<LaneSet> sets = {kNoLanes, kAllLanes};
    for (uint32_t id = 0; id < p.values.values.size(); ++id) {
        const LaneSet set = p.lanes().of(id);
        if (std::find(sets.begin(), sets.end(), set) == sets.end()) sets.push_back(set);
    }
    return sets;
}

std::vector<WordFact> all_facts(const Program& p) {
    std::vector<WordFact> facts;
    for (LaneSet defined : all_sets(p))
        for (LaneSet no_hard : all_sets(p)) {
            if (!p.lanes().within(defined, no_hard)) continue;
            for (Domain domain : {Domain::Data, Domain::MaskLo, Domain::MaskHi, Domain::Ambiguous})
                facts.push_back({defined, no_hard, domain, domain == Domain::MaskLo});
        }
    return facts;
}

// a <= b: a claims no more than b.
bool below(const LaneSets& lanes, const WordFact& a, const WordFact& b) {
    return lanes.within(a.defined_in, b.defined_in) && lanes.within(a.no_hard_in, b.no_hard_in) &&
           join(a.domain, b.domain) == a.domain && (a.loaded || !b.loaded);
}

TEST(IrWordFacts, ValidityAndDomainJoinsAreTheLaterOfTheTwo) {
    EXPECT_EQ(join(D, A), A);
    EXPECT_EQ(join(A, H), H);
    EXPECT_EQ(join(Domain::Data, Domain::MaskLo), Domain::MaskLo);
    EXPECT_EQ(join(Domain::MaskLo, Domain::MaskHi), Domain::Ambiguous);
}

TEST(IrWordFacts, TheJoinIsACommutativeAssociativeIdempotentLowerBound) {
    const auto p = analyze(nested_program(), {{vgpr_word(0), D}});
    ASSERT_GE(all_sets(*p).size(), 6u);
    const LaneSets& lanes = p->lanes();
    const auto facts = all_facts(*p);
    for (const WordFact& a : facts) {
        EXPECT_EQ(lanes.join(a, a), a);
        for (const WordFact& b : facts) {
            const WordFact ab = lanes.join(a, b);
            ASSERT_EQ(ab, lanes.join(b, a));
            ASSERT_TRUE(below(lanes, ab, a) && below(lanes, ab, b));
            ASSERT_TRUE(lanes.within(ab.defined_in, ab.no_hard_in));
        }
    }
}

TEST(IrWordFacts, TheJoinIsAssociativeAndMonotone) {
    const auto p = analyze(nested_program(), {{vgpr_word(0), D}});
    const LaneSets& lanes = p->lanes();
    const auto facts = all_facts(*p);
    for (const WordFact& a : facts)
        for (const WordFact& b : facts)
            for (const WordFact& c : facts) {
                ASSERT_EQ(lanes.join(lanes.join(a, b), c), lanes.join(a, lanes.join(b, c)));
                if (below(lanes, a, b))
                    ASSERT_TRUE(below(lanes, lanes.join(a, c), lanes.join(b, c)));
            }
}

// The two arms of a saved mask, each writing v3: together they cover the saved mask.
TEST(IrWordFacts, TheSecondArmOfAPartitionCompletesTheSavedMask) {
    const auto p =
        analyze({s_mov64(0, kExec), v_cmpx(v(0), 0), v_mov(3, 128), s_andn2_64(kExec, 0, kExec),
                 v_mov(3, 129), s_mov64(kExec, 0), v_mov(4, v(3)), kEndpgm},
                {{vgpr_word(0), D}});
    EXPECT_EQ(p->at(3, vgpr_word(3)), D);
    EXPECT_EQ(p->at(4, vgpr_word(3)), H);
    EXPECT_EQ(p->at(6, vgpr_word(3)), D);
}

TEST(IrWordFacts, OneArmLeavesTheOtherLanesHard) {
    const auto p = analyze({s_mov64(0, kExec), v_cmpx(v(0), 0), v_mov(3, 128), s_mov64(kExec, 0),
                            v_mov(4, v(3)), kEndpgm},
                           {{vgpr_word(0), D}});
    EXPECT_EQ(p->at(4, vgpr_word(3)), H);
}

// Two-sided: defined inside the owner, arbitrary outside it (#5202 gap 2).
TEST(IrWordFacts, ANarrowedWriteOverAnArbitraryWordIsTwoSided) {
    const std::vector<uint32_t> words = {
        s_mov64(0, kExec), v_cmpx(v(0), 0), v_mov(3, 128), kNop, s_mov64(kExec, 0), kNop, kEndpgm};
    const auto p = analyze(words, {{vgpr_word(0), D}, {vgpr_word(3), A}});
    EXPECT_EQ(p->at(3, vgpr_word(3)), D);
    EXPECT_EQ(p->at(5, vgpr_word(3)), A);
    WordFactOptions one_sided;
    one_sided.ablations.one_sided = true;
    const auto q = analyze(words, {{vgpr_word(0), D}, {vgpr_word(3), A}}, one_sided);
    EXPECT_EQ(q->at(5, vgpr_word(3)), H);
}

// if (vcc) { v3 = 0 } reached only with EXEC non-empty: at the merge v3 is good in the arm's EXEC
// on both edges, because the skip edge has no lane there.
TEST(IrWordFacts, TheExeczSkipEdgeKeepsTheArmsOwner) {
    const std::vector<uint32_t> words = {v_cmpx(v(0), 0), sopp(kExecz, 1), v_mov(3, 128),
                                         v_mov(4, v(3)), kEndpgm};
    const auto p = analyze(words, {{vgpr_word(0), D}});
    EXPECT_EQ(p->at(3, vgpr_word(3)), D);
    WordFactOptions plain;
    plain.ablations.no_exec_empty_edges = true;
    EXPECT_EQ(analyze(words, {{vgpr_word(0), D}}, plain)->at(3, vgpr_word(3)), H);
}

// The refused twin: an ordinary branch over the write skips it with lanes active.
TEST(IrWordFacts, AnSccSkipEdgeDoesNotKeepIt) {
    const auto p =
        analyze({v_cmpx(v(0), 0), sopp(kScc1, 1), v_mov(3, 128), v_mov(4, v(3)), kEndpgm},
                {{vgpr_word(0), D}, {kSccWord, D}});
    EXPECT_EQ(p->at(3, vgpr_word(3)), H);
}

TEST(IrWordFacts, ExecnzNotTakenIsTheEmptyEdge) {
    // s_cbranch_execnz arm; s_branch merge; arm: v3 = 0; merge.
    const auto p = analyze(
        {v_cmpx(v(0), 0), sopp(kExecnz, 1), sopp(2, 1), v_mov(3, 128), v_mov(4, v(3)), kEndpgm},
        {{vgpr_word(0), D}});
    EXPECT_EQ(p->at(4, vgpr_word(3)), D);
}

// The second arm of an if/else is skipped with EXEC empty: the first arm then covered the whole
// saved mask, so v3 is good in it on both edges.
TEST(IrWordFacts, SkippingAnEmptySecondArmKeepsTheWholeMask) {
    const auto p =
        analyze({s_mov64(0, kExec), v_cmpx(v(0), 0), v_mov(3, 128), s_andn2_64(kExec, 0, kExec),
                 sopp(kExecz, 1), v_mov(3, 129), s_mov64(kExec, 0), v_mov(4, v(3)), kEndpgm},
                {{vgpr_word(0), D}});
    EXPECT_EQ(p->at(7, vgpr_word(3)), D);
}

// loop: v3 = v3 + v5; the header's fact is the join of the preheader and the back edge.
std::vector<uint32_t> carried_loop(uint32_t body) {
    return {kNop, body, v_cmp(v(0), 0), sopp(kVccnz, -3), v_mov(4, v(3)), kEndpgm};
}

TEST(IrWordFacts, ALoopCarriedWordNeedsBothTheSeedAndTheBackEdge) {
    const uint32_t body = v_add(3, v(3), 5);
    const Entry good = {{vgpr_word(0), D}, {vgpr_word(3), D}, {vgpr_word(5), D}};
    EXPECT_EQ(analyze(carried_loop(body), good)->at(4, vgpr_word(3)), D);
    Entry arbitrary = good;
    arbitrary[vgpr_word(5)] = A;
    EXPECT_EQ(analyze(carried_loop(body), arbitrary)->at(4, vgpr_word(3)), A);
    EXPECT_EQ(analyze(carried_loop(body), arbitrary)->at(1, vgpr_word(3)), A);
    Entry hard = good;
    hard[vgpr_word(5)] = H;
    EXPECT_EQ(analyze(carried_loop(body), hard)->at(1, vgpr_word(3)), H);
}

// A chain v3 <- v4 <- v5 <- v6 through the loop: the bad seed needs one iteration per link.
TEST(IrWordFacts, TheFixpointIteratesUntilTheChainSettles) {
    const auto p = analyze({v_mov(3, v(4)), v_mov(4, v(5)), v_mov(5, v(6)), v_cmp(v(0), 0),
                            sopp(kVccnz, -5), kNop, kEndpgm},
                           {{vgpr_word(0), D}, {vgpr_word(4), D}, {vgpr_word(5), D}});
    EXPECT_EQ(p->at(1, vgpr_word(3)), H);
    EXPECT_GE(p->facts->transfers(), 5u);
    WordFactOptions single;
    single.ablations.loop_written_hard = true;
    EXPECT_EQ(analyze({v_mov(3, 128), v_cmp(v(0), 0), sopp(kVccnz, -3), kEndpgm},
                      {{vgpr_word(0), D}, {vgpr_word(3), D}}, single)
                  ->at(0, vgpr_word(3)),
              H);
}

// A fact named after an EXEC value the body defines is about the previous iteration's lanes when
// it comes round the back edge.
TEST(IrWordFacts, ABodyOwnerDoesNotSurviveTheBackEdge) {
    // loop: exec = s[4:5]; use v3; cmpx; v3 = 0; back while VCC.
    const auto p = analyze({s_mov64(4, kExec), s_mov64(kExec, 4), v_mov(4, v(3)), v_cmpx(v(0), 0),
                            v_mov(3, 128), v_cmp(v(0), 0), sopp(kVccnz, -6), kEndpgm},
                           {{vgpr_word(0), D}});
    EXPECT_EQ(p->at(2, vgpr_word(3)), H);
    EXPECT_EQ(p->fact(2, vgpr_word(3)).defined_in, kNoLanes);
}

// A narrowing loop: `exec &= cmp` each iteration. What the body writes under its EXEC is good in
// the header's (narrower) EXEC, whose value is the header's own phi.
TEST(IrWordFacts, ANarrowingLoopKeepsAWordInTheHeadersExec) {
    const auto p = analyze({v_mov(3, 128), kNop, v_mov(5, v(3)), v_mov(3, 129), v_cmpx(v(0), 0),
                            sopp(kExecnz, -5), kEndpgm},
                           {{vgpr_word(0), D}});
    EXPECT_EQ(p->at(2, vgpr_word(3)), D);
    // The same with v3 written only under a narrowed entry.
    const auto q = analyze({v_cmpx(v(0), 0), v_mov(3, 128), kNop, v_mov(5, v(3)), v_mov(3, 129),
                            v_cmpx(v(0), 0), sopp(kExecnz, -5), kEndpgm},
                           {{vgpr_word(0), D}});
    EXPECT_EQ(q->at(3, vgpr_word(3)), D);
}

TEST(IrWordFacts, AnUnmentionedWordKeepsItsEntryFact) {
    const auto p = analyze({kNop, kEndpgm}, {{vgpr_word(9), A}});
    EXPECT_EQ(p->at(0, vgpr_word(9)), A);
    EXPECT_EQ(p->at(0, vgpr_word(8)), H);
}

TEST(IrWordFacts, ANarrowedEntryIsNotEveryLane) {
    WordFactOptions resumed;
    resumed.entry_exec_full = false;
    const std::vector<uint32_t> words = {v_mov(3, 128), kNop, s_mov64(kExec, 193), kNop, kEndpgm};
    const auto p = analyze(words, {}, resumed);
    EXPECT_EQ(p->at(1, vgpr_word(3)), D);
    EXPECT_EQ(p->at(3, vgpr_word(3)), H);
    EXPECT_EQ(analyze(words, {})->at(3, vgpr_word(3)), D);
}

}   // namespace
