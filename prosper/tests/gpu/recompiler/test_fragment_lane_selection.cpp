// The lane certificate (#5580): when Any(P) may become the lane's own P. Each refusal arm changes one
// fact of an admitted graph, so an arm that starts passing names the rule that was lost.
#include "gpu/recompiler/spirv_fragment_lane_selection.hpp"
#include "fixtures/spirv_fragment_lane_fixtures.hpp"
#include "gpu/recompiler/spirv_fragment_vote_lowering.hpp"
#include <gtest/gtest.h>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kLoad = 61, kExtract = 81, kCopy = 83, kAnd = 167, kNot = 168, kSelect = 169,
                   kAdd = 128, kAny = 335, kPhi = 245, kUndef = 1;
// Blocks.
constexpr uint32_t kHeader = 1, kTrue = 2, kFalse = 3, kMerge = 4;
// Values: a varying mask, a uniform setting, the predicate `mask AND setting`, its vote, and state.
constexpr uint32_t kFalseWord = 10, kMask = 11, kSetting = 12, kPredicate = 13, kVote = 14,
                   kState = 15, kOther = 16, kNewTrue = 17, kKeptTrue = 18, kNewFalse = 19,
                   kKeptFalse = 20, kResult = 21, kWild = 22, kInner = 23;

FragmentLaneValue boolean(uint32_t opcode, std::vector<uint32_t> operands, uint32_t block) {
    FragmentLaneValue value;
    value.opcode = opcode;
    value.operands = std::move(operands);
    value.word = value.boolean = true;
    value.total = opcode != kLoad && opcode != kUndef;
    value.block = block;
    return value;
}
FragmentLaneValue word(uint32_t opcode, std::vector<uint32_t> operands, uint32_t block) {
    auto value = boolean(opcode, std::move(operands), block);
    value.boolean = false;
    return value;
}

// if (any(mask && setting)) state = mask ? a : state; else state = mask ? b : state;
FragmentLaneGraph two_arms() {
    FragmentLaneGraph graph;
    auto& v = graph.values;
    v[kFalseWord] = boolean(42, {}, 0);
    v[kFalseWord].constant = true;
    v[kMask] = boolean(kLoad, {}, kHeader);
    v[kSetting] = boolean(kLoad, {}, kHeader);
    v[kPredicate] = boolean(kSelect, {kMask, kSetting, kFalseWord}, kHeader);
    v[kVote] = boolean(kAny, {kPredicate}, kHeader);
    v[kState] = word(kLoad, {}, kHeader);
    v[kOther] = word(kLoad, {}, kHeader);
    v[kWild] = boolean(kUndef, {}, 0);
    v[kNewTrue] = word(kAdd, {kState, kState}, kTrue);
    v[kKeptTrue] = word(kSelect, {kMask, kNewTrue, kState}, kTrue);
    v[kNewFalse] = word(kAdd, {kState, kOther}, kFalse);
    v[kKeptFalse] = word(kSelect, {kMask, kNewFalse, kState}, kFalse);
    v[kResult] = word(kPhi, {kKeptTrue, kKeptFalse}, kMerge);
    v[kResult].phi_predecessors = {kTrue, kFalse};
    graph.uniform = {kFalseWord, kSetting};
    graph.live = {kResult};
    graph.blocks[kHeader] = {{},  {kMask, kSetting, kPredicate}, {kTrue, kFalse}, kVote, kMerge,
                             true};
    graph.blocks[kTrue] = {{}, {kState, kMask, kNewTrue}, {kMerge}, 0, 0, true};
    graph.blocks[kFalse] = {{}, {kState, kOther, kMask, kNewFalse}, {kMerge}, 0, 0, true};
    graph.blocks[kMerge] = {{kResult}, {kResult}, {}, 0, 0, false};
    graph.votes = {{kVote, kPredicate, kHeader, true}};
    return graph;
}
// Drops the FALSE block: the header branches to the TRUE block or straight to the merge.
void make_one_arm(FragmentLaneGraph& graph, uint32_t skipped_value) {
    graph.values[kResult].operands = {kKeptTrue, skipped_value};
    graph.values[kResult].phi_predecessors = {kTrue, kHeader};
    graph.blocks.erase(kFalse);
    graph.blocks[kHeader].successors = {kTrue, kMerge};
}
bool admitted(const FragmentLaneGraph& graph) {
    return prove_fragment_lane_selections(graph).contains(kVote);
}

TEST(FragmentLaneSelection, MaskedStateInBothArmsIsAdmitted) {
    EXPECT_TRUE(admitted(two_arms()));
}

TEST(FragmentLaneSelection, AVaryingSettingIsRefused) {
    // Mask on, setting off: this lane would take the FALSE side while another lane's setting sends
    // the wave to the TRUE side, and the two sides compute different states.
    auto graph = two_arms();
    graph.uniform.erase(kSetting);
    EXPECT_FALSE(admitted(graph));
}

TEST(FragmentLaneSelection, UnmaskedStateIsRefusedInEitherArm) {
    auto graph = two_arms();
    graph.values[kKeptTrue] = word(kCopy, {kNewTrue}, kTrue);
    EXPECT_FALSE(admitted(graph));
    graph = two_arms();
    graph.values[kKeptFalse] = word(kCopy, {kNewFalse}, kFalse);
    EXPECT_FALSE(admitted(graph));
    // The same difference is harmless when nothing reads the merged value.
    graph.live.clear();
    EXPECT_TRUE(admitted(graph));
}

TEST(FragmentLaneSelection, DifferentKeptStatesAreRefused) {
    auto graph = two_arms();
    graph.values[kKeptFalse].operands[2] = kOther;
    EXPECT_FALSE(admitted(graph));
}

TEST(FragmentLaneSelection, FloatSelectsAreNotForwarded) {
    auto graph = two_arms();
    for (uint32_t id : {kKeptTrue, kKeptFalse}) graph.values[id].word = false;
    EXPECT_FALSE(admitted(graph));
}

TEST(FragmentLaneSelection, OneArmSkipNeedsNoUniformPart) {
    auto graph = two_arms();
    graph.uniform = {kFalseWord};
    graph.values[kPredicate] = boolean(kCopy, {kMask}, kHeader);
    make_one_arm(graph, kState);
    EXPECT_TRUE(admitted(graph));
    graph.values[kResult].operands = {kKeptTrue, kOther};
    EXPECT_FALSE(admitted(graph));
}

TEST(FragmentLaneSelection, AnInstructionThatMayNotBecomePerLaneIsRefused) {
    for (uint32_t block : {kTrue, kFalse}) {
        auto graph = two_arms();
        graph.blocks[block].per_lane = false;
        EXPECT_FALSE(admitted(graph)) << block;
    }
}

TEST(FragmentLaneSelection, ReadsNeedAOneArmSkip) {
    // ADR 0039: a lane that moves to the FALSE side may not run a read there, and a two-sided
    // selection is refused whichever arm holds it.
    for (uint32_t block : {kTrue, kFalse}) {
        auto graph = two_arms();
        graph.blocks[block].reads = true;
        EXPECT_FALSE(admitted(graph)) << block;
    }
    auto graph = two_arms();
    graph.blocks[kHeader].reads = graph.blocks[kMerge].reads = true;   // outside the region
    EXPECT_TRUE(admitted(graph));
    make_one_arm(graph, kState);
    graph.blocks[kTrue].reads = true;
    EXPECT_TRUE(admitted(graph));
    // The proof of the merged value does not change.
    graph.values[kResult].operands[1] = kOther;
    EXPECT_FALSE(admitted(graph));
    // Skipping on TRUE puts the read on the side that gains lanes.
    graph.values[kResult].operands[1] = kState;
    graph.blocks[kHeader].successors = {kMerge, kTrue};
    EXPECT_FALSE(admitted(graph));
    graph.blocks[kTrue].reads = false;
    EXPECT_TRUE(admitted(graph));
}

TEST(FragmentLaneSelection, LoopsOtherReadersAndSideEntriesAreRefused) {
    auto graph = two_arms();
    graph.has_loop = true;
    EXPECT_FALSE(admitted(graph));
    graph = two_arms();
    graph.votes[0].only_controls_its_block = false;
    EXPECT_FALSE(admitted(graph));
    graph = two_arms();
    graph.blocks[9] = {{}, {}, {kFalse}, 0, 0, true};
    EXPECT_FALSE(admitted(graph));
    graph.blocks[9].successors = {kMerge};
    EXPECT_FALSE(admitted(graph));
    graph = two_arms();
    graph.blocks[kMerge].uses.push_back(kNewTrue);   // a region value read without a Phi
    EXPECT_FALSE(admitted(graph));
}

TEST(FragmentLaneSelection, FalseSideMayNotPublishAnUndefinedValue) {
    // `mask AND wild` is FALSE for a masked-off lane only if `wild` is defined. A lane that newly
    // enters the FALSE side would compute it there for the first time.
    auto graph = two_arms();
    graph.values[kKeptTrue] = boolean(kCopy, {kFalseWord}, kTrue);
    graph.values[kKeptFalse] = boolean(kAnd, {kMask, kWild}, kFalse);
    graph.values[kResult].boolean = true;
    EXPECT_FALSE(admitted(graph));
    graph.values[kKeptFalse] = boolean(kSelect, {kMask, kWild, kFalseWord}, kFalse);
    EXPECT_TRUE(admitted(graph));
    // The TRUE side only loses lanes, so there the AND is accepted.
    graph.values[kKeptTrue] = boolean(kAnd, {kMask, kWild}, kTrue);
    EXPECT_TRUE(admitted(graph));
}

TEST(FragmentLaneSelection, SkippedEdgeMayNotPublishAnUndefinedValue) {
    // A lane that now skips the region publishes the header's value instead of the region's.
    constexpr uint32_t kHeld = 25;
    auto graph = two_arms();
    graph.values[kResult].boolean = true;
    graph.values[kKeptTrue] = boolean(kCopy, {kFalseWord}, kTrue);
    graph.values[kHeld] = boolean(kAnd, {kMask, kWild}, kHeader);
    make_one_arm(graph, kHeld);
    EXPECT_FALSE(admitted(graph));
    graph.values[kHeld] = boolean(kSelect, {kMask, kWild, kFalseWord}, kHeader);
    EXPECT_TRUE(admitted(graph));
    // On the region's own edge the same AND is accepted.
    graph.values[kKeptTrue] = boolean(kAnd, {kMask, kWild}, kTrue);
    make_one_arm(graph, kFalseWord);
    EXPECT_TRUE(admitted(graph));
}

TEST(FragmentLaneSelection, UniformPartIsFoundInEveryConjunctionForm) {
    for (uint32_t opcode : {kSelect, kAnd})
        for (bool setting_first : {false, true}) {
            auto graph = two_arms();
            std::vector<uint32_t> operands{kMask, kSetting};
            if (setting_first) operands = {kSetting, kMask};
            if (opcode == kSelect) operands.push_back(kFalseWord);
            graph.values[kPredicate] = boolean(opcode, operands, kHeader);
            // `setting ? mask : false` does not evaluate the mask when the setting is off, so it does
            // not vouch for a mask that may be undefined.
            EXPECT_EQ(admitted(graph), !(opcode == kSelect && setting_first))
                << opcode << setting_first;
            graph.uniform.erase(kSetting);
            EXPECT_FALSE(admitted(graph)) << opcode << setting_first;
        }
    // `mask ? setting : true` is not a conjunction.
    auto graph = two_arms();
    constexpr uint32_t kTrueWord = 26;
    graph.values[kTrueWord] = graph.values[kFalseWord];
    graph.values[kTrueWord].literal = 1;
    graph.values[kPredicate] = boolean(kSelect, {kMask, kSetting, kTrueWord}, kHeader);
    EXPECT_FALSE(admitted(graph));
}

TEST(FragmentLaneSelection, AnExtractDoesNotVouchForTheWholeVector) {
    constexpr uint32_t kVector = 27, kPart = 28, kWildWord = 29;
    auto graph = two_arms();
    graph.values[kWildWord] = boolean(kUndef, {}, 0);
    graph.values[kVector] = word(80, {kState, kWildWord}, kHeader);
    graph.values[kVector].word = false;
    graph.values[kPart] = boolean(kExtract, {kVector}, kHeader);
    graph.values[kMask] = boolean(kCopy, {kPart}, kHeader);
    EXPECT_TRUE(admitted(graph));
    graph.values[kKeptTrue] = boolean(kCopy, {kFalseWord}, kTrue);
    graph.values[kKeptFalse] = boolean(kAnd, {kMask, kWildWord}, kFalse);
    graph.values[kResult].boolean = true;
    EXPECT_FALSE(admitted(graph));
}

TEST(FragmentLaneSelection, FalseSideMayNotBranchOnAnUndefinedValue) {
    constexpr uint32_t kThen = 5, kJoin = 6;
    const auto nested = [&](uint32_t opcode, std::vector<uint32_t> operands) {
        auto graph = two_arms();
        graph.values[kInner] = boolean(opcode, std::move(operands), kFalse);
        graph.blocks[kFalse].successors = {kThen, kJoin};
        graph.blocks[kFalse].condition = kInner;
        graph.blocks[kFalse].merge = kJoin;
        graph.blocks[kThen] = {{}, {}, {kJoin}, 0, 0, true};
        graph.blocks[kJoin] = {{}, {}, {kMerge}, 0, 0, true};
        return graph;
    };
    EXPECT_TRUE(admitted(nested(kNot, {kMask})));
    EXPECT_TRUE(admitted(nested(kSelect, {kMask, kWild, kFalseWord})));
    EXPECT_FALSE(admitted(nested(kAnd, {kMask, kWild})));
    EXPECT_FALSE(admitted(nested(kCopy, {kWild})));
}

TEST(FragmentLaneSelection, ANestedVoteMayRelyOnItsCertifiedOuterVote) {
    // Outer: any(mask) skips a region that holds the two-arm selection above, now without masks on
    // its state. Only lanes with the mask on reach the inner selection, and for them mask AND
    // setting is the uniform setting.
    constexpr uint32_t kOuter = 7, kEnd = 8, kOuterVote = 30, kFinal = 31, kMaskedResult = 32;
    auto graph = two_arms();
    graph.values[kKeptTrue] = word(kCopy, {kNewTrue}, kTrue);
    graph.values[kKeptFalse] = word(kCopy, {kNewFalse}, kFalse);
    graph.values[kMask].block = graph.values[kState].block = graph.values[kOther].block = kOuter;
    graph.values[kSetting].block = kOuter;
    graph.values[kOuterVote] = boolean(kAny, {kMask}, kOuter);
    graph.values[kMaskedResult] = word(kSelect, {kMask, kResult, kState}, kMerge);
    graph.values[kFinal] = word(kPhi, {kMaskedResult, kState}, kEnd);
    graph.values[kFinal].phi_predecessors = {kMerge, kOuter};
    graph.live = {kResult, kFinal};
    graph.blocks[kOuter] = {{}, {kMask}, {kHeader, kEnd}, kOuterVote, kEnd, true};
    graph.blocks[kMerge] = {{kResult}, {kResult, kMask, kState}, {kEnd}, 0, 0, true};
    graph.blocks[kEnd] = {{kFinal}, {kFinal}, {}, 0, 0, false};
    graph.votes = {{kVote, kPredicate, kHeader, true}, {kOuterVote, kMask, kOuter, true}};
    EXPECT_EQ(prove_fragment_lane_selections(graph).size(), 2u);
    // No lane changes sides in the inner selection, so both of its arms may read.
    auto reading = graph;
    reading.blocks[kTrue].reads = reading.blocks[kFalse].reads = true;
    EXPECT_EQ(prove_fragment_lane_selections(reading).size(), 2u);
    // On the outer FALSE side the mask is off, so nothing vouches for the inner selection.
    auto inverted = graph;
    inverted.blocks[kOuter].successors = {kEnd, kHeader};
    EXPECT_FALSE(prove_fragment_lane_selections(inverted).contains(kVote));
    // An outer vote that is not certified restricts nothing.
    auto unproved = graph;
    unproved.values[kFinal].operands[1] = kOther;
    EXPECT_TRUE(prove_fragment_lane_selections(unproved).empty());
    // Nor does an outer vote on an unrelated mask.
    auto unrelated = graph;
    unrelated.values[kWild] = boolean(kLoad, {}, kOuter);
    unrelated.votes[1].predicate = kWild;
    unrelated.values[kOuterVote].operands = {kWild};
    unrelated.values[kMaskedResult].operands[0] = kWild;
    const auto proved = prove_fragment_lane_selections(unrelated);
    EXPECT_TRUE(proved.contains(kOuterVote));
    EXPECT_FALSE(proved.contains(kVote));
    // The unrelated outer skip may still read, but not the inner selection that lanes can move in.
    unrelated.values[kKeptTrue] = word(kSelect, {kMask, kNewTrue, kState}, kTrue);
    unrelated.values[kKeptFalse] = word(kSelect, {kMask, kNewFalse, kState}, kFalse);
    EXPECT_EQ(prove_fragment_lane_selections(unrelated).size(), 2u);
    unrelated.blocks[kFalse].reads = true;
    const auto with_read = prove_fragment_lane_selections(unrelated);
    EXPECT_TRUE(with_read.contains(kOuterVote));
    EXPECT_FALSE(with_read.contains(kVote));
}

TEST(FragmentLaneSelection, ModulesReachTheProofWithTheRightFacts) {
    namespace lanes = prosper::test::fragment_lanes;
    for (const auto& fixture : lanes::fixtures()) {
        const auto lowered = lower_fragment_votes(lanes::make_module(fixture.shape), true, true);
        EXPECT_EQ(lowered.refusal,
                  fixture.admitted ? FragmentVoteRefusal::None : FragmentVoteRefusal::UnprovedVote)
            << fixture.name;
        EXPECT_EQ(lowered.lane_votes, fixture.admitted ? fixture.votes : 0u) << fixture.name;
    }
    // Without buffer-read authority the setting is not uniform.
    EXPECT_EQ(lower_fragment_votes(lanes::make_module(lanes::Shape::TwoArms)).refusal,
              FragmentVoteRefusal::UnprovedVote);
}
}   // namespace
