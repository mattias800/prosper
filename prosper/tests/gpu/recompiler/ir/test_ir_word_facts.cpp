// test_ir_word_facts -- IR_CONTROL_FLOW_PLAN step 8b: the lattice laws, the EXEC-confined facts
// at merges, the EXEC-empty edge and the loop fixpoint of ir/analysis (ADR 0038).
#include "gpu/recompiler/ir/analysis/branch_conditions.hpp"
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

using namespace prosper::test::word_facts;
using prosper::test::cfg_streams::kBranch;
using prosper::test::cfg_streams::kEndpgm;
using prosper::test::cfg_streams::kExecnz;
using prosper::test::cfg_streams::kExecz;
using prosper::test::cfg_streams::kNop;
using prosper::test::cfg_streams::kScc0;
using prosper::test::cfg_streams::kScc1;
using prosper::test::cfg_streams::kVccnz;
using prosper::test::cfg_streams::kVccz;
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
    // Unions of two and of three.
    for (size_t round = 0; round < 2; ++round)
        for (const LaneSet a : std::vector<LaneSet>(sets))
            for (const LaneSet b : std::vector<LaneSet>(sets)) {
                const LaneSet both = p.lanes().unite(a, b);
                if (std::find(sets.begin(), sets.end(), both) == sets.end()) sets.push_back(both);
            }
    return sets;
}

std::vector<WordFact> all_facts(const Program& p) {
    std::vector<WordFact> facts;
    for (LaneSet defined : all_sets(p))
        for (LaneSet no_hard : all_sets(p)) {
            if (!p.lanes().within(defined, no_hard)) continue;
            for (Domain domain : {Domain::Data, Domain::DataAndBool, Domain::MaskLo, Domain::MaskHi,
                                  Domain::Ambiguous})
                facts.push_back(
                    {defined, no_hard, domain, domain == Domain::MaskLo,
                     domain == Domain::MaskHi ? kUnknownMask : uint32_t{!holds_dword(domain)}});
        }
    return facts;
}

// a <= b: a claims no more than b.
bool below(const LaneSets& lanes, const WordFact& a, const WordFact& b) {
    return lanes.within(a.defined_in, b.defined_in) && lanes.within(a.no_hard_in, b.no_hard_in) &&
           join(a.domain, b.domain) == a.domain && (a.mask == b.mask || a.mask == kUnknownMask) &&
           (a.loaded || !b.loaded);
}

TEST(IrWordFacts, ValidityAndDomainJoinsAreTheLaterOfTheTwo) {
    EXPECT_EQ(join(D, A), A);
    EXPECT_EQ(join(A, H), H);
    EXPECT_EQ(join(Domain::Data, Domain::MaskLo), Domain::MaskLo);
    EXPECT_EQ(join(Domain::DataAndBool, Domain::Data), Domain::DataAndBool);
    EXPECT_EQ(join(Domain::MaskHi, Domain::DataAndBool), Domain::MaskHi);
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

// if (a) x = .. else if (b) x = .. else x = ..: before the last arm x is known in two sets of lanes
// and in no one that holds both. Demon's Souls' compute program 0x4048952300 (pc 404-606).
TEST(IrWordFacts, ArmsWithinTheSecondArmCompleteEveryLane) {
    for (const int missing : {-1, 1, 5, 7}) {
        std::vector<uint32_t> words = {v_cmpx(v(0), 0),
                                       v_mov(3, 128),
                                       sop1(0x08, kExec, kExec),   // s_not_b64 exec, exec
                                       s_mov64(0, kExec),
                                       v_cmpx(v(1), 0),
                                       v_mov(3, 129),
                                       s_andn2_64(kExec, 0, kExec),
                                       v_mov(3, 130),
                                       s_mov64(kExec, 193),
                                       v_mov(4, v(3)),
                                       kEndpgm};
        if (missing >= 0) words[static_cast<size_t>(missing)] = kNop;
        const auto p = analyze(words, {{vgpr_word(0), D}, {vgpr_word(1), D}});
        EXPECT_EQ(p->at(9, vgpr_word(3)), missing < 0 ? D : H) << "without step " << missing;
    }
}

TEST(IrWordFacts, OneArmLeavesTheOtherLanesHard) {
    const auto p = analyze({s_mov64(0, kExec), v_cmpx(v(0), 0), v_mov(3, 128), s_mov64(kExec, 0),
                            v_mov(4, v(3)), kEndpgm},
                           {{vgpr_word(0), D}});
    EXPECT_EQ(p->at(4, vgpr_word(3)), H);
}

// v_movreld_b32 v3, v1 below an EXEC that lost lanes: M0 picks the register, so any from v3 up may
// have v1 in the active lanes, and every other lane keeps what it had. A light loop of Silent Hill
// 2's compute program 0x48c0f3c800 (pc 954) stores into an array of registers this way.
TEST(IrWordFacts, ARelativeWriteKeepsTheLanesItCannotReach) {
    constexpr uint32_t kMovreldV3V1 = 0x7E068501u;
    for (const bool known : {true, false}) {
        const auto p =
            analyze({v_mov(3, 128), v_mov(4, 128), s_mov64(0, kExec), v_cmpx(v(0), 0),
                     known ? v_mov(1, 128) : kNop, kMovreldV3V1, s_mov64(kExec, 0), kNop, kEndpgm},
                    {{vgpr_word(0), D}, {kM0Word, D}});
        // v1 unknown in the active lanes: so may be every register from v3 up.
        EXPECT_EQ(p->at(6, vgpr_word(4)), known ? D : H);
        EXPECT_EQ(p->at(7, vgpr_word(4)), known ? D : H) << "all lanes on again";
    }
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

// The index waterfall of Little Nightmares III's compute program 0x418795600: s[24:25] holds the lanes
// still to serve, and SCC says whether one is left. v3 is known in every lane once none is.
TEST(IrWordFacts, SccSaysThatAWaterfallHasServedEveryLane) {
    constexpr uint32_t kSkipWait = 0xbf8c0000u;   // s_waitcnt: leaves SCC alone
    const auto after = [&](uint32_t take_out, uint32_t between) {
        const std::vector<uint32_t> words = {s_mov64(6, kExec),   // 0
                                             s_mov64(24, kExec),
                                             v_readfirstlane(5, 14),   // 2, the header
                                             v_cmpx(5, 14),
                                             v_mov(3, 128),
                                             take_out,   // 5
                                             s_mov64(kExec, 24),
                                             between,
                                             sopp(kScc1, -7),   // 8: to 2
                                             s_mov64(kExec, 6),
                                             v_mov(4, v(3)),   // 10
                                             kEndpgm};
        return analyze(words, {{vgpr_word(14), D}, {kSccWord, D}})->at(10, vgpr_word(3));
    };
    const uint32_t served = s_andn2_64(24, 24, kExec);
    EXPECT_EQ(after(served, kSkipWait), D);
    EXPECT_EQ(after(served, s_add32(9, 128, 128)), H) << "SCC is the sum's";
    EXPECT_EQ(after(sop2(0x0f, 24, 24, kExec), kSkipWait), H) << "the lanes served stay on";
}

// s_and_saveexec_b64 sets SCC from the new EXEC.
TEST(IrWordFacts, ASavedExecAndSccSayThatNoLaneIsOn) {
    const auto merged = [](uint32_t term) {
        return analyze({v_cmp(v(0), 0), s_and_saveexec(2, kVcc), sopp(term, 1), v_mov(3, 128),
                        v_mov(4, v(3)), kEndpgm},
                       {{vgpr_word(0), D}})
            ->at(4, vgpr_word(3));
    };
    EXPECT_EQ(merged(kScc0), D);
    EXPECT_EQ(merged(kScc1), H) << "skipped with lanes on";
}

// The refused twin: an ordinary branch over the write skips it with lanes active.
TEST(IrWordFacts, AnSccSkipEdgeDoesNotKeepIt) {
    const auto p =
        analyze({v_cmpx(v(0), 0), sopp(kScc1, 1), v_mov(3, 128), v_mov(4, v(3)), kEndpgm},
                {{vgpr_word(0), D}, {kSccWord, D}});
    EXPECT_EQ(p->at(3, vgpr_word(3)), H);
}

// SCC from a Hard word, VCC from an Arbitrary one, EXEC from a Defined one, and the VCC of a
// program entered with half of it.
TEST(IrWordFacts, ABranchConditionIsJudgedOverTheWholeWave) {
    const auto validities = [](const std::vector<uint32_t>& words, const Entry& entry) {
        const auto p = analyze(words, entry);
        std::vector<std::pair<WordId, Validity>> out;
        for (const BranchCondition& c : branch_conditions(p->cfg, p->ins, *p->facts, 64))
            out.emplace_back(c.word, c.validity);
        return out;
    };
    using Expected = std::vector<std::pair<WordId, Validity>>;
    const Entry entry = {{vgpr_word(0), D}, {vgpr_word(1), A}, {kVccWord, D}};
    EXPECT_EQ(validities({s_add32(9, 7, 7), sopp(kScc1, 0), v_cmp(v(1), 0), sopp(kVccnz, 0),
                          v_cmpx(v(0), 0), sopp(kExecz, 0), kEndpgm},
                         entry),
              (Expected{{kSccWord, H}, {kVccWord, A}, {kExecWord, D}}));
    EXPECT_EQ(validities({sopp(kVccnz, 0), kEndpgm}, entry), (Expected{{kVccWord, H}}));
    // A compare writes its bit in every lane, a Defined zero where EXEC is off.
    EXPECT_EQ(validities({v_cmpx(v(0), 0), v_cmp(v(0), 0), sopp(kVccnz, 0), kEndpgm}, entry),
              (Expected{{kVccWord, D}}));
    // A branch nothing reaches is not counted.
    EXPECT_EQ(validities({sopp(2, 1), sopp(kScc1, 0), kEndpgm}, entry), Expected{});
}

// A phase entered under a narrowed EXEC, with a word written under it: known until EXEC widens.
TEST(IrWordFacts, TheEntryMayNameTheLanesOfItsOwnExec) {
    const auto p = analyze({v_mov(4, v(3)), s_mov64(kExec, 193), v_mov(5, v(3)), kEndpgm}, {});
    const WordFacts facts(p->cfg, p->ins, p->values,
                          [](WordId word) {
                              return word == vgpr_word(3) ? WordFact{.defined_in = kEntryLanes,
                                                                     .no_hard_in = kEntryLanes}
                                                          : WordFact{};
                          },
                          {.entry_exec_full = false});
    EXPECT_EQ(facts.validity(0, 0, vgpr_word(3)), D);
    EXPECT_EQ(facts.validity(0, 2, vgpr_word(3)), H);
}

// s7 is read from a lane of the narrowed EXEC: whatever it says is known only while one is on.
TEST(IrWordFacts, ABranchBelowAnExeczKnowsThatALaneIsOn) {
    const uint32_t read = v_readfirstlane(7, 3), test = s_add32(9, 7, 7);
    const Entry entry = {{vgpr_word(0), D}, {vgpr_word(5), A}};
    const auto last = [&](std::vector<uint32_t> words) {
        words.insert(words.end(), {sopp(kScc1, 0), kEndpgm});
        const auto p = analyze(words, entry);
        return branch_conditions(p->cfg, p->ins, *p->facts, 64).back().validity;
    };
    const uint32_t narrow = v_cmpx(v(0), 0), fill = v_mov(3, v(0));
    EXPECT_EQ(last({narrow, fill, sopp(kExecz, 4), read, test, kNop}), D);
    EXPECT_EQ(last({narrow, fill, sopp(kExecz, 4), v_mov(3, v(5)), read, test}), A);
    EXPECT_EQ(last({narrow, fill, read, test}), H);                      // nobody asked
    EXPECT_EQ(last({narrow, fill, sopp(kExecz, 0), read, test}), H);     // both ways lead there
    EXPECT_EQ(last({narrow, fill, sopp(kExecnz, 3), read, test}), H);    // the way with none on
    EXPECT_EQ(last({sopp(kExecz, 5), narrow, fill, read, test}), H);     // of a wider EXEC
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

// `outer` lanes run a loop whose EXEC loses lanes every pass, until none is left. The outer EXEC
// is then restored and v3 read, as compute cs_05c366158238a527cb5969c5 does.
Validity after_loop(const std::vector<uint32_t>& body, uint32_t outer = v_cmpx(v(0), 0),
                    Validity before = H) {
    std::vector<uint32_t> words = {s_mov64(0, kExec), outer, s_mov64(4, kExec)};
    words.insert(words.end(), body.begin(), body.end());
    words.push_back(sopp(kExecnz, -static_cast<int>(body.size()) - 1));
    words.insert(words.end(), {s_mov64(kExec, 4), v_mov(5, v(3)), kEndpgm});
    const auto p = analyze(words, {{vgpr_word(0), D}, {vgpr_word(3), before}, {kSccWord, D}});
    return p->at(static_cast<uint32_t>(words.size()) - 2, vgpr_word(3));
}

TEST(IrWordFacts, AWordEveryPassWritesIsKnownWhereLanesLeftTheLoop) {
    const uint32_t leave = v_cmpx(v(0), 0), write = v_mov(3, 128);
    EXPECT_EQ(after_loop({write, leave}), D);
    EXPECT_EQ(after_loop({write, leave}, kNop), D) << "a loop under the entry's EXEC";
    EXPECT_EQ(after_loop({write, leave}, leave, A), D);
    // Skipping the write only while EXEC is empty skips nothing.
    EXPECT_EQ(after_loop({sopp(kExecz, 2), write, leave}), D);
    // A lane that leaves before the write never gets it.
    EXPECT_EQ(after_loop({leave, write}), H);
    EXPECT_EQ(after_loop({leave, write}, leave, A), A);
    EXPECT_EQ(after_loop({write, leave, v_mov(3, v(1))}), H) << "and is not overwritten later";
    // A pass that skips the write.
    EXPECT_EQ(after_loop({sopp(kScc1, 1), write, leave}), H);
}

// v3 comes in good in lanes that have nothing to do with the loop's (cs_7bfa8caf80a931bfae361d5a).
TEST(IrWordFacts, AWordGoodInOtherLanesBeforeTheLoopIsKnownAfterIt) {
    const uint32_t narrow = v_cmpx(v(0), 0);
    const auto run = [&](uint32_t in_loop) {
        const auto p = analyze({s_mov64(0, kExec), narrow, v_mov(3, 128), s_mov64(kExec, 0), narrow,
                                s_mov64(4, kExec), sopp(kExecz, 3), in_loop, narrow,
                                sopp(kExecnz, -4), s_mov64(kExec, 4), v_mov(5, v(3)), kEndpgm},
                               {{vgpr_word(0), D}});
        return p->at(11, vgpr_word(3));
    };
    EXPECT_EQ(run(v_mov(3, 129)), D);
    EXPECT_EQ(run(v_mov(3, v(7))), H) << "written on every pass, with a hard word";
    EXPECT_EQ(run(kNop), H);
}

// A waterfall that takes the lanes it is done with out of EXEC and out of a mask it carries, s23,
// and puts EXEC back to s23 before the pass ends (Silent Hill 2's compute program 0x4a41102600).
// v3 is unknown before the loop. Lanes that fail the last compare leave EXEC but stay in s23.
TEST(IrWordFacts, ALoopThatNarrowsItsOwnMaskKnowsAWordInAllOfIt) {
    const std::vector<uint32_t> loop = {
        0xbe830380u, 0xbe97037eu,   // s3 = 0; s23 = exec_lo
        0xbf0a8603u, 0x8500807eu, 0xbeea0300u, 0xbefe0300u, 0xbf86000cu,   // while s3 < 6
        0xd4c20002u, 0x00020203u,   // s2 = lanes where v1 == s3
        0x8a7e0200u, 0x8a170217u, 0xbf880007u,   // exec_lo = s0 & ~s2; s23 &= ~s2
        0x4a060203u, 0x7daa0685u,   // v3 = s3 + v1; v_cmpx_ne_u32 5, v3
        0xbefe0317u, 0x7daa0687u,   // exec_lo = s23; v_cmpx_ne_u32 7, v3
        0xbf880002u, 0x81038103u, 0xbf82ffefu, kNop,        kEndpgm};
    constexpr uint32_t kLastCompare = 14;
    const auto last_read = [&](std::initializer_list<std::pair<size_t, uint32_t>> changes) {
        auto words = loop;
        for (const auto& [at, word] : changes) words[at] = word;
        WordFactOptions options;
        options.wave_size = 32;
        return analyze(words,
                       {{vgpr_word(1), Validity::Defined},
                        {kExecWord, Validity::Defined},
                        {kExecWord + 1, Validity::Defined}},
                       options)
            ->at(kLastCompare, vgpr_word(3));
    };
    EXPECT_EQ(last_read({}), Validity::Defined);
    EXPECT_EQ(last_read({{10, 0x8a170417u}}), Validity::Hard) << "s23 loses other lanes than EXEC";
    EXPECT_EQ(last_read({{10, 0x87170217u}}), Validity::Hard) << "s23 keeps what EXEC loses";
    EXPECT_EQ(last_read({{1, 0xbe970305u}}), Validity::Hard) << "s23 need not hold EXEC at first";
    EXPECT_EQ(last_read({{12, 0x7daa0285u}, {13, 0x4a060203u}}), Validity::Hard)
        << "v3 is written in some of the lanes only";
}

// The ray march of Silent Hill 2's compute program 0x4a010b0000: s[2:3] loses the lanes that give up,
// before EXEC does; a hit leaves EXEC alone. After the loop EXEC = s[2:3], the lanes with a hit.
// Nothing is known of v3 and v5 before the loop. v5 is written before any lane leaves, v3 after
// the first ones have.
TEST(IrWordFacts, TheLanesALoopKeepsInItsMaskAreKnownAtEveryWayOut) {
    const std::vector<uint32_t> loop = {s_mov64(4, kExec),   // 0
                                        s_mov64(2, kExec),
                                        sopp(kExecz, 12),   // 2, the header: to 15
                                        v_mov(5, 128),
                                        v_cmp(v(0), 1),
                                        s_and_64(2, 2, kVcc),   // 5
                                        s_and_64(kExec, kExec, kVcc),
                                        sopp(kVccz, 7),   // to 15
                                        v_mov(3, 128),
                                        v_cmpx(v(0), 2),
                                        sopp(kExecz, 4),   // 10, to 15
                                        v_cmp(v(0), 1),
                                        s_andn2_64(kExec, kExec, kVcc),
                                        s_andn2_64(2, 2, kVcc),
                                        sopp(kExecnz, -13),   // to 2
                                        s_mov64(kExec, 2),   // 15
                                        v_add(4, v(3), 5),
                                        kEndpgm};
    const auto read = [&](WordId word, std::initializer_list<std::pair<size_t, uint32_t>> changes) {
        auto words = loop;
        for (const auto& [at, with] : changes) words[at] = with;
        return analyze(words, {{vgpr_word(0), D}, {vgpr_word(1), D}, {vgpr_word(2), D}})
            ->at(16, word);
    };
    EXPECT_EQ(read(vgpr_word(3), {}), D);
    EXPECT_EQ(read(vgpr_word(5), {}), D);
    // Either order; and v5 in every lane that entered.
    EXPECT_EQ(read(vgpr_word(3), {{5, loop[6]}, {6, loop[5]}, {12, loop[13]}, {13, loop[12]}}), D);
    EXPECT_EQ(read(vgpr_word(5), {{15, s_mov64(kExec, 4)}}), D);
    EXPECT_EQ(read(vgpr_word(3), {{15, s_mov64(kExec, 4)}}), H);
    // The mask keeps the lanes that gave up.
    EXPECT_EQ(read(vgpr_word(3), {{5, kNop}}), H);
    // It loses other lanes than EXEC does.
    EXPECT_EQ(read(vgpr_word(3), {{5, s_and_64(2, 2, 4)}}), H);
    // The loop is left at 7 with lanes on that never wrote v3.
    EXPECT_EQ(read(vgpr_word(3), {{7, sopp(kVccnz, 7)}}), H);
    // VCC is zero there, but EXEC was not ANDed with it.
    EXPECT_EQ(read(vgpr_word(3), {{6, s_and_64(kExec, kExec, 4)}}), H);
}

// v3 is written in the lanes of the carried mask s[2:3] and read in EXEC's. EXEC lies within the mask
// while every pass takes the same lanes out of both.
TEST(IrWordFacts, ExecLiesWithinTheMaskThatLosesTheSameLanes) {
    const auto read = [](uint32_t last) {
        return analyze({v_cmp(v(1), 0), s_mov64(6, kVcc), s_mov64(2, kExec),   // 3, the header:
                        v_cmp(v(0), 1), s_and_64(kExec, kExec, kVcc), s_and_64(2, 2, kVcc),
                        s_mov64(4, kExec), s_mov64(kExec, 2), v_mov(3, 128), s_mov64(kExec, 4),
                        v_add(4, v(3), 1),   // 10
                        v_cmp(v(0), 1), last, s_andn2_64(2, 2, kVcc), sopp(kExecnz, -12), kEndpgm},
                       {{vgpr_word(0), D}, {vgpr_word(1), D}})
            ->at(10, vgpr_word(3));
    };
    EXPECT_EQ(read(s_andn2_64(kExec, kExec, kVcc)), D);
    EXPECT_EQ(read(s_andn2_64(kExec, kExec, 6)), H);
    EXPECT_EQ(read(kNop), H);
}

TEST(IrWordFacts, OnlyTheLanesThatEnteredTheLoopAreKnownAfterIt) {
    const uint32_t leave = v_cmpx(v(0), 0);
    const auto p = analyze({s_mov64(0, kExec), leave, v_mov(3, 128), leave, sopp(kExecnz, -3),
                            s_mov64(kExec, 0), v_mov(5, v(3)), kEndpgm},
                           {{vgpr_word(0), D}});
    EXPECT_EQ(p->at(6, vgpr_word(3)), H) << "s[0:1] is wider than the EXEC that entered";
    // Two ways into the loop with different EXECs.
    const auto q = analyze({s_mov64(4, kExec), sopp(kScc1, 1), leave, v_mov(3, 128), leave,
                            sopp(kExecnz, -3), s_mov64(kExec, 4), v_mov(5, v(3)), kEndpgm},
                           {{vgpr_word(0), D}, {kSccWord, D}});
    EXPECT_EQ(q->at(7, vgpr_word(3)), H);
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

// The census names "an all-lanes EXEC given an owner and lost at a join" when only this loss
// reproduces the old verdict, so it must not lose a word confined to a narrower EXEC, nor one the
// launch defined.
TEST(IrWordFacts, TheAllLanesOwnerAblationLosesNothingElse) {
    // EXEC = `mask`; v3 = v2; a branch, and the read in the block after it.
    const auto read = [](uint32_t mask, WordId word, bool ablate) {
        WordFactOptions options;
        options.ablations.full_exec_owner_lost = ablate;
        const auto p = analyze(
            {s_mov64(kExec, mask), v_mov(3, v(2)), 0xbf840000u, v_mov(4, v(3)), 0xbf810000u},
            {{vgpr_word(2), Validity::Defined},
             {kVcc, Validity::Defined},
             {kVcc + 1, Validity::Defined}},
            options);
        return p->at(3, word);
    };
    constexpr uint32_t kMinusOne = 193;
    EXPECT_EQ(read(kMinusOne, vgpr_word(3), false), Validity::Defined);
    EXPECT_EQ(read(kMinusOne, vgpr_word(3), true), Validity::Hard);
    EXPECT_EQ(read(kMinusOne, vgpr_word(2), true), Validity::Defined);
    EXPECT_EQ(read(kVcc, vgpr_word(3), true), Validity::Defined);
}

// How a wave operation starts: every lane goes on, and the lanes that were off give a constant.
// v3 is written in the lanes of `written`; D = EXEC, EXEC = `source` | ~EXEC (S_ORN2_SAVEEXEC_B64); v5 = v3 in
// the lanes of VCC, else 0; EXEC = -1; the answer is v5 in every lane. s[10:11] is a launch
// mask.
Validity selected_word(uint32_t source, uint32_t saved_to, std::vector<uint32_t> before = {}) {
    std::vector<uint32_t> words = {v_cmp(v(0), 0), s_and_saveexec(0, kVcc), s_mov64(4, kExec),
                                   v_mov(3, 128)};
    words.insert(words.end(), before.begin(), before.end());
    const std::vector<uint32_t> rest = {sop1(0x28, saved_to, source), v_cndmask(5, 128, 3),
                                        s_mov64(kExec, 193), v_mov(6, v(5)), kEndpgm};
    words.insert(words.end(), rest.begin(), rest.end());
    const auto p = analyze(words, {{vgpr_word(0), D}, {10, D}, {11, D}});
    return p->at(static_cast<uint32_t>(words.size() - 2), vgpr_word(5));
}

TEST(IrWordFacts, ASelectReadsItsSecondSourceOnlyInTheLanesOfItsMask) {
    EXPECT_EQ(selected_word(kExec, kVcc), D);
    EXPECT_EQ(selected_word(4, kVcc), D);   // s[4:5] is a copy of EXEC
    EXPECT_EQ(selected_word(0, kVcc), D);   // s[0:1] is the wider EXEC of before
    // VCC = s[10:11] in any lane: the select takes v3 where nothing wrote it.
    EXPECT_EQ(selected_word(kExec, 8, {s_and_64(kVcc, 0, 10)}), H);
}

TEST(IrWordFacts, OrNotExecIsEveryLaneOnlyWhenItsSourceCoversExec) {
    // s[8:9] = a mask nothing relates to EXEC: lanes outside both stay off, and v5 is not written there.
    EXPECT_EQ(selected_word(8, kVcc, {s_and_64(8, 4, 10)}), H);
}

constexpr uint32_t kActing = 10, kCount = 9;   // s10: a lane's number; s9: S_FLBIT's count
constexpr uint32_t bit(uint32_t lanes) {
    return 128 + lanes;   // an inline integer
}
std::vector<uint32_t> readlane(uint32_t lane) {   // s8 = v3 of that lane
    return {0xD7600008u, v(3) | lane << 9};
}

// v3, unknown before, is written under the EXEC `narrow` leaves, and one lane of it goes to s8.
Validity broadcast(const std::vector<uint32_t>& narrow, uint32_t lane, bool branch = true,
                   bool lanes_from_zero = true, uint32_t wave_size = 64) {
    std::vector<uint32_t> words = narrow;
    if (branch) words.push_back(sopp(kExecz, 1));
    words.push_back(v_mov(3, 128));
    const std::vector<uint32_t> read = readlane(lane);
    words.insert(words.end(), read.begin(), read.end());
    if (lane >= bit(0)) words.push_back(s_mov64(kExec, 193));   // read by every lane
    words.push_back(v_mov(6, 8));
    words.push_back(kEndpgm);
    WordFactOptions options;
    options.lanes_from_zero = lanes_from_zero;
    options.wave_size = wave_size;
    const auto p = analyze(words, {{vgpr_word(0), D}, {12, D}, {13, D}}, options);
    uint32_t at = 0;
    while (p->ins[at].fmt != Rdna2Format::VOP1 || p->ins[at].dst.value != 6) ++at;
    return p->at(at, 8);
}

// An arbitrary element of a known buffer is only arbitrary; of an unknown one it could be anything. The
// buffer here was chosen where its descriptor was loaded, and s[4:7] themselves were lost since.
TEST(IrWordFacts, AReadOfAChosenBufferDoesNotAskForItsDescriptorWords) {
    const std::vector<uint32_t> words{0xe0302000u, 0x80010100u, kEndpgm};   // v1 = s[4:7][v0]
    WordFactOptions options;
    const auto loaded = [&](Validity index) {
        return analyze(words, {{vgpr_word(0), index}}, options)->at(1, vgpr_word(1));
    };
    EXPECT_EQ(loaded(A), H);
    options.chosen_buffer_reads = {0};
    EXPECT_EQ(loaded(A), A);
    EXPECT_EQ(loaded(H), H);
}

TEST(IrWordFacts, TheLaneExecIsCutToIsWritten) {
    EXPECT_EQ(broadcast({s_and_64(kExec, kExec, bit(1))}, bit(0)), D);
    EXPECT_EQ(broadcast({s_and_64(kExec, bit(5), kExec)}, bit(0)), D);
    EXPECT_EQ(broadcast({s_and_64(kExec, kExec, bit(5))}, bit(2), false), D);
    EXPECT_EQ(broadcast({s_mov64(kExec, bit(1))}, bit(0)), D);
    EXPECT_EQ(broadcast({s_andn2_64(kExec, kExec, bit(2))}, bit(0)), D);
    EXPECT_EQ(broadcast({s_and_64(0, kExec, bit(1)), s_or_64(kExec, 0, bit(2))}, bit(1)), D);
    EXPECT_EQ(broadcast({sop2(0x0e, kExec, kExec, bit(1))}, bit(0), true, true, 32), D);
}

TEST(IrWordFacts, AnotherLaneThanExecIsCutToIsNot) {
    EXPECT_EQ(broadcast({s_and_64(kExec, kExec, bit(1))}, bit(1)), H);
    EXPECT_EQ(broadcast({s_and_64(kExec, kExec, bit(4))}, bit(0)), H);
    EXPECT_EQ(broadcast({s_andn2_64(kExec, kExec, bit(1))}, bit(0)), H);
    // A wave can be too short for lane 2, and the branch is then taken.
    EXPECT_EQ(broadcast({s_and_64(kExec, kExec, bit(4))}, bit(2)), H);
    // Lane 0 may have been off before.
    EXPECT_EQ(broadcast({v_cmpx(v(0), 0), s_and_64(kExec, kExec, bit(1))}, bit(0)), H);
    // s[12:13] can be anything.
    EXPECT_EQ(broadcast({s_or_64(kExec, 12, bit(2))}, bit(0)), H);
    EXPECT_EQ(
        broadcast({s_and_64(0, kExec, bit(2)), s_or_64(0, 0, 12), s_andn2_64(kExec, kExec, 0)},
                  bit(0)),
        H);
    // A stage whose lanes need not start at 0.
    EXPECT_EQ(broadcast({s_and_64(kExec, kExec, bit(1))}, bit(0), true, false), H);
}

std::vector<uint32_t> first_lane(std::vector<uint32_t> after = {}) {
    after.insert(after.begin(), {v_cmpx(v(0), 0), sop1(0x14, kActing, kExec)});
    return after;
}
std::vector<uint32_t> last_lane(uint32_t size = 63, uint32_t subtract = 0x01) {
    return {v_cmpx(v(0), 0), sop1(0x16, kCount, kExec), sop2(subtract, kActing, bit(size), kCount)};
}

// v6 = s8 is asked for where EXEC is not empty.
TEST(IrWordFacts, TheFirstOrLastLaneOfExecIsWritten) {
    EXPECT_EQ(broadcast(first_lane(), kActing, false), D);
    EXPECT_EQ(broadcast(last_lane(), kActing, false), D);
    EXPECT_EQ(broadcast(last_lane(63, 0x03), kActing, false), D);
    EXPECT_EQ(broadcast(first_lane(), kActing, false, false), D);   // any stage
    const std::vector<uint32_t> through_vcc = {v_cmpx(v(0), 0), sop1(0x16, kVcc, kExec),
                                               sop2(0x03, kActing, bit(63), kVcc)};
    EXPECT_EQ(broadcast(through_vcc, kActing, false), D);
}

TEST(IrWordFacts, ALaneNumberThatIsNotOneOfExecsSaysNothing) {
    EXPECT_EQ(broadcast(last_lane(62), kActing, false), H);
    EXPECT_EQ(broadcast(first_lane({sop2(0x00, kActing, kActing, bit(1))}), kActing, false), H);
    // EXEC narrowed after the scan: the lane may have left it, and v3 is not written there.
    EXPECT_EQ(broadcast(first_lane({v_cmpx(v(0), 0)}), kActing, false), H);
    // EXEC widened: the reader's lanes are not those the scan was of.
    EXPECT_EQ(broadcast(first_lane({s_mov64(kExec, 12)}), kActing, false), H);
    // A compare writes VCC between the count and the subtraction.
    EXPECT_EQ(broadcast({v_cmpx(v(0), 0), sop1(0x16, kVcc, kExec), v_cmp(v(0), 0),
                         sop2(0x03, kActing, bit(63), kVcc)},
                        kActing, false),
              H);
    // The other register.
    EXPECT_EQ(broadcast(last_lane(), kCount, false), H);
    // S_MOVRELD_B32 writes the register M0 selects.
    EXPECT_EQ(broadcast(first_lane({sop1(0x30, 0, bit(1))}), kActing, false), H);
}

// v3 is written in the lanes the scan is of. `then` comes between that and the read of the lane.
Validity scanned_word(const std::vector<uint32_t>& then) {
    std::vector<uint32_t> words = {v_cmpx(v(0), 0), sop1(0x14, kActing, kExec), v_mov(3, 128)};
    words.insert(words.end(), then.begin(), then.end());
    const std::vector<uint32_t> read = readlane(kActing);
    words.insert(words.end(), read.begin(), read.end());
    words.insert(words.end(), {v_mov(6, 8), kEndpgm});
    const auto p = analyze(words, {{vgpr_word(0), D}, {12, D}, {13, D}, {kSccWord, D}});
    return p->at(static_cast<uint32_t>(p->ins.size() - 2), 8);
}

TEST(IrWordFacts, TheScanIsOfTheExecTheReaderIsWithinAndOnEveryPath) {
    EXPECT_EQ(scanned_word({}), D);
    EXPECT_EQ(scanned_word({v_cmpx(v(0), 0)}), D);   // still one of the lanes that wrote v3
    EXPECT_EQ(scanned_word({sopp(kScc0, 0)}), D);
    // The scan may have been of no lane at all.
    EXPECT_EQ(scanned_word({s_mov64(kExec, 193)}), H);
    // On one of two paths s10 is another number.
    EXPECT_EQ(scanned_word({sopp(kScc0, 1), s_mov32(kActing, bit(1))}), H);
    EXPECT_EQ(scanned_word({sopp(kScc0, 2), s_mov32(kActing, bit(1)), sopp(kBranch, 0)}), H);
}

// A loop that serves the lanes of a mask one at a time, with every lane on for the work. v3 is
// written in the lanes of EXEC; s[0:1] = those lanes. `enter` comes before the loop and `clear` ends
// a pass; s8 is v3 of the lane being served.
Validity served_word(const std::vector<uint32_t>& enter, const std::vector<uint32_t>& clear) {
    std::vector<uint32_t> words = {v_cmpx(v(0), 0), v_mov(3, 128), s_mov64(0, kExec)};
    words.insert(words.end(), enter.begin(), enter.end());
    std::vector<uint32_t> loop = {sop1(0x14, kActing, 0), s_mov64(kExec, 193)};
    const std::vector<uint32_t> read = readlane(kActing);
    loop.insert(loop.end(), read.begin(), read.end());
    loop.push_back(v_mov(6, 8));
    const auto asked =
        static_cast<uint32_t>(words.size() + loop.size() - 2);   // readlane is two words
    loop.insert(loop.end(), clear.begin(), clear.end());
    words.insert(words.end(), loop.begin(), loop.end());
    words.push_back(sopp(kScc1, -static_cast<int>(loop.size()) - 1));
    words.push_back(kEndpgm);
    const auto p = analyze(words, {{vgpr_word(0), D}, {12, D}, {13, D}, {kSccWord, D}});
    return p->at(asked, 8);
}

constexpr uint32_t s_cmp_lg_64(uint32_t mask, uint32_t with = 128) {
    return 0xBF130000u | with << 8 | mask;
}

TEST(IrWordFacts, EachLaneOfAMaskThatIsServedInTurnIsWritten) {
    const uint32_t clear = sop1(0x1c, 0, kActing), again = s_cmp_lg_64(0);
    const uint32_t none = sopp(kExecz, 8);
    EXPECT_EQ(served_word({none}, {clear, again}), D);
    // A vector instruction between the comparison and the branch leaves SCC alone.
    EXPECT_EQ(served_word({sopp(kExecz, 9)}, {clear, again, v_mov(7, 128)}), D);
    // S_BCNT1 of the mask says the same.
    EXPECT_EQ(served_word({none}, {clear, sop1(0x10, 14, 0)}), D);
    // So does the SCC of the operation that takes the served lanes out.
    const uint32_t take = s_andn2_64(0, 0, 12), none_left = sopp(kExecz, 7);
    EXPECT_EQ(served_word({none_left}, {take}), D);
    EXPECT_EQ(served_word({}, {take}), H);
    EXPECT_EQ(served_word({none}, {take, s_add32(9, 128, 128)}), H) << "SCC is the sum's";
    EXPECT_EQ(served_word({none}, {take, s_andn2_64(14, 0, 12)}), H) << "SCC is another mask's";
    // S_AND_SAVEEXEC_B64 s[0:1], s[12:13]: SCC is the new EXEC's and says nothing of s[0:1].
    EXPECT_EQ(served_word({none_left}, {sop1(0x24, 0, 12)}), H);
    // Nothing says that there is a lane to serve: S_FF1 of zero is no lane's number.
    EXPECT_EQ(served_word({}, {clear, again}), H);
    EXPECT_EQ(served_word({none}, {clear, s_cmp_lg_64(12)}), H);
    // Another mask, whose lanes need not have written v3.
    EXPECT_EQ(served_word({none}, {s_mov64(0, 12), again}), H);
    // A lane put back.
    EXPECT_EQ(served_word({none}, {sop1(0x1e, 0, 14), again}), H);
}

// Minus "every lane" is lane 0, and v_readfirstlane_b32 under every lane reads it.
TEST(IrWordFacts, MinusExecIsItsLowestLane) {
    const auto first = [](std::vector<uint32_t> negate, bool lanes_from_zero = true) {
        std::vector<uint32_t> words = {s_mov64(kExec, 193)};
        words.insert(words.end(), negate.begin(), negate.end());
        const std::vector<uint32_t> rest = {
            s_mov64(kExec, kVcc), v_mov(3, 128),
            s_mov64(kExec, 193),  0x7E100503u /* v_readfirstlane_b32 s8, v3 */,
            v_mov(6, 8),          kEndpgm};
        words.insert(words.end(), rest.begin(), rest.end());
        WordFactOptions options;
        options.lanes_from_zero = lanes_from_zero;
        options.guest_words = true;   // EXEC is read as two numbers
        const auto p = analyze(words, {{12, D}, {13, D}, {kSccWord, D}}, options);
        return p->at(static_cast<uint32_t>(words.size() - 2), 8);
    };
    const uint32_t low = sop2(0x01, kVcc, 128, kExec);
    const uint32_t high = sop2(0x05, kVcc + 1, 128, kExec + 1);
    EXPECT_EQ(first({low, high}), D);
    EXPECT_EQ(first({low, v_mov(7, 128), high}), D);
    EXPECT_EQ(first({low, high}, false), H);   // a stage whose lanes need not start at 0
    EXPECT_EQ(first({low, 0xBF000000u, high}), H);   // S_CMP replaces the borrow
    EXPECT_EQ(first({sop2(0x03, kVcc, 128, kExec), high}), H);   // S_SUB_I32 leaves no borrow
    EXPECT_EQ(first({low, sop2(0x05, kVcc + 1, bit(1), kExec + 1)}), H);
    EXPECT_EQ(first({low, sop2(0x05, kVcc + 1, 128, 12)}), H);
}

// The loop's first pass reads the lane s10 had before the program.
TEST(IrWordFacts, AScanBehindALoopsBackEdgeIsNotTheFirstPasses) {
    std::vector<uint32_t> words = readlane(kActing);
    words.insert(words.end(), {v_mov(6, 8), sop1(0x14, kActing, kExec),
                               sopp(kScc0 + 1, static_cast<uint32_t>(-5) & 0xffffu), kEndpgm});
    const WordFactOptions region{.entry_exec_full = false};
    const auto p = analyze(words, {}, region);
    p->facts = std::make_unique<WordFacts>(
        p->cfg, p->ins, p->values,
        [](WordId word) {   // v3 as an earlier part of the program left it: in the region's lanes
            return word == vgpr_word(3) ? WordFact{kEntryLanes, kEntryLanes}
                                        : uniform_fact(word < vgpr_word(0) ? D : H);
        },
        region);
    EXPECT_EQ(p->ins[p->ins.size() - 2].simm16, -5);
    EXPECT_EQ(p->at(1, 8), H);
}

// s8 = v3 of the lane that wrote it, or of one that did not once EXEC has been narrowed.
TEST(IrWordFacts, TheLaneReadIsJudgedInTheExecThatWasScanned) {
    const auto source = [](bool narrowed) {
        std::vector<uint32_t> words = {v_cmpx(v(0), 0), sop1(0x14, kActing, kExec)};
        if (narrowed) words.push_back(v_cmpx(v(0), 0));
        words.push_back(v_mov(3, 128));
        const std::vector<uint32_t> read = readlane(kActing);
        words.insert(words.end(), read.begin(), read.end());
        words.push_back(kEndpgm);
        const auto p = analyze(words, {{vgpr_word(0), D}, {12, D}, {13, D}});
        const auto at = static_cast<uint32_t>(p->ins.size() - 2);
        return p->facts->read_validity(0, at, vgpr_word(3));
    };
    EXPECT_EQ(source(false), D);
    EXPECT_NE(source(true), D);
}

// The lane whose thread has X = 0 writes v3, and lane 0 of it goes to s8.
Validity first_thread_word(LaneNumberInV0 v0, uint32_t compare = 0x85, uint32_t save = 0x37,
                           std::vector<uint32_t> before = {}, bool entry_full = true,
                           uint32_t number = 0) {
    std::vector<uint32_t> words = std::move(before);
    const std::vector<uint32_t> read = readlane(bit(0));
    words.insert(words.end(), {0x7c000000u | compare << 17 | bit(number), sop1(save, 12, kVcc),
                               sopp(kExecz, 1), v_mov(3, 128), s_mov64(kExec, 12)});
    words.insert(words.end(), read.begin(), read.end());
    words.insert(words.end(), {v_mov(6, 8), kEndpgm});
    const auto p =
        analyze(words, {{vgpr_word(0), D}, {kSccWord, D}},
                {.entry_exec_full = entry_full, .lanes_from_zero = true, .v0_at_entry = v0});
    return p->at(static_cast<uint32_t>(p->ins.size() - 2), 8);
}

TEST(IrWordFacts, TheThreadWithXZeroIsLaneZeroOfItsGroup) {
    EXPECT_EQ(lane_number_in_v0(64, 1, 1, 64), (LaneNumberInV0{64, true}));
    EXPECT_EQ(lane_number_in_v0(8, 8, 1, 64), (LaneNumberInV0{8, true}));
    EXPECT_EQ(lane_number_in_v0(128, 2, 1, 64), (LaneNumberInV0{64, false}));
    EXPECT_EQ(lane_number_in_v0(48, 1, 1, 64), (LaneNumberInV0{64, true}));
    EXPECT_EQ(lane_number_in_v0(65, 1, 1, 64), (LaneNumberInV0{64, false}));
    EXPECT_EQ(lane_number_in_v0(48, 2, 1, 64), LaneNumberInV0{});

    constexpr LaneNumberInV0 one_wave{64, true};
    EXPECT_EQ(first_thread_word({}), H);
    EXPECT_EQ(first_thread_word(one_wave), D);
    EXPECT_EQ(first_thread_word(one_wave, 0xc5), D);   // unsigned
    EXPECT_EQ(first_thread_word(one_wave, 0x82, 0x24), D);   // v0 == 0 and EXEC
    EXPECT_EQ(first_thread_word(one_wave, 0x82), H);   // the other lanes
    // The second wave's lane 0 has X = 64, and with 8 columns lane 8 has X = 0 too: the branch
    // over the write can be taken, or the write says nothing about lane 0 alone.
    EXPECT_EQ(first_thread_word({64, false}), H);
    EXPECT_EQ(first_thread_word({8, true}), D);   // lane 0 is still one of them
    // v0 is another number by then; and lane 0 is not known to be on.
    EXPECT_EQ(first_thread_word(one_wave, 0x85, 0x37, {v_mov(0, 128)}), H);
    EXPECT_EQ(first_thread_word(one_wave, 0x85, 0x37, {}, false), H);
    // v0 == 64 holds in no lane of a row of 64.
    EXPECT_EQ(first_thread_word(one_wave, 0x82, 0x37, {}, true, 64), D);
}

// Two loops share the middle: the inner one's branch comes before the write of v0, and only the outer
// one's brings that write round to the comparison.
TEST(IrWordFacts, TheLaunchsV0IsGoneAfterAnOverlappingLoopWroteIt) {
    const auto word = [](uint32_t written) {
        std::vector<uint32_t> words = {0x7d0a0080u, sop1(0x37, 12, kVcc), v_mov(3, 128),
                                       s_mov64(kExec, 12)};
        const std::vector<uint32_t> read = readlane(bit(0));
        words.insert(words.end(), read.begin(), read.end());
        const auto back = [&](uint32_t target) {
            words.push_back(
                sopp(kScc0 + 1, (target - static_cast<uint32_t>(words.size()) - 1) & 0xffffu));
        };
        words.push_back(v_mov(6, 8));   // 6: the outer loop returns here
        back(0);
        words.push_back(v_mov(written, 128));
        back(6);
        words.push_back(kEndpgm);
        const auto p = analyze(words, {{vgpr_word(0), D}, {kSccWord, D}},
                               {.lanes_from_zero = true, .v0_at_entry = {64, true}});
        return p->at(5, 8);
    };
    EXPECT_EQ(word(9), D);
    EXPECT_EQ(word(0), H);
}

// A lane that is off compares as 0, so EXEC = vcc need not hold lane 0.
TEST(IrWordFacts, AComparisonOfTheLaunchsV0UnderAPartialExecShowsNoLaneOn) {
    const auto word = [](bool full) {
        std::vector<uint32_t> words = {0x7d040080u, s_mov64(kExec, kVcc), v_mov(3, 128)};
        const std::vector<uint32_t> read = readlane(bit(0));
        words.insert(words.end(), read.begin(), read.end());
        words.push_back(kEndpgm);
        const auto p =
            analyze(words, {{vgpr_word(0), D}},
                    {.entry_exec_full = full, .lanes_from_zero = true, .v0_at_entry = {64, true}});
        return p->at(static_cast<uint32_t>(p->ins.size() - 1), 8);
    };
    EXPECT_EQ(word(true), D);
    EXPECT_EQ(word(false), H);
}

// In a loop that writes v0 at its end, only the first pass has the launch's.
TEST(IrWordFacts, TheLaunchsV0IsGoneAfterALoopWroteIt) {
    const auto loop = [](uint32_t written) {
        std::vector<uint32_t> words = {0x7d0a0080u, sop1(0x37, 12, kVcc), v_mov(3, 128),
                                       s_mov64(kExec, 12)};
        const std::vector<uint32_t> read = readlane(bit(0));
        words.insert(words.end(), read.begin(), read.end());
        words.insert(words.end(), {v_mov(6, 8), v_mov(written, 128),
                                   sopp(kScc0 + 1, static_cast<uint32_t>(-9) & 0xffffu), kEndpgm});
        const auto p = analyze(words, {{vgpr_word(0), D}, {kSccWord, D}},
                               {.lanes_from_zero = true, .v0_at_entry = {64, true}});
        return p->at(5, 8);
    };
    EXPECT_EQ(loop(9), D);
    EXPECT_EQ(loop(0), H);
}

// The Blood of Dawnwalker 0x2b80aa3000 pc 2708: whatever VCC was made of, where the branch finds it
// zero it is the number zero.
TEST(IrWordFacts, WhereABranchFindsVccZeroItIsKnown) {
    for (const uint32_t wave : {32u, 64u}) {
        SCOPED_TRACE(wave);
        WordFactOptions options;
        options.wave_size = wave;
        const Validity high = wave == 64 ? D : H;   // Wave32 tests VCC_LO alone
        const auto code = [](uint32_t branch) {
            return std::vector<uint32_t>{sopp(branch, 2), s_add32(9, 106, 107), sopp(2, 1),
                                         s_add32(9, 106, 107), kEndpgm};
        };
        const auto taken = analyze(code(kVccz), {}, options);
        EXPECT_EQ(taken->at(1, kVccWord), H);
        EXPECT_EQ(taken->at(3, kVccWord), D);
        EXPECT_EQ(taken->at(3, kVccWord + 1), high);
        const auto passed = analyze(code(kVccnz), {}, options);
        EXPECT_EQ(passed->at(1, kVccWord), D);
        EXPECT_EQ(passed->at(1, kVccWord + 1), high);
        EXPECT_EQ(passed->at(3, kVccWord), H);
        // A branch to the next instruction proves nothing.
        EXPECT_EQ(
            analyze({sopp(kVccz, 0), s_add32(9, 106, 107), kEndpgm}, {}, options)->at(1, kVccWord),
            H);
    }
}

}   // namespace
