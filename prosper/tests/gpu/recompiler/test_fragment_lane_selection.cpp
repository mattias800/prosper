// The lane certificate (#5580): when Any(P) may become the lane's own P. Each refusal arm changes one
// fact of an admitted graph, so an arm that starts passing names the rule that was lost.
#include "gpu/recompiler/spirv_fragment_lane_selection.hpp"
#include <gtest/gtest.h>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kLoad = 61, kCopy = 83, kAnd = 167, kNot = 168, kSelect = 169, kAdd = 128,
                   kAny = 335, kPhi = 245, kUndef = 1;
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
    graph.values[kResult].operands = {kKeptTrue, kState};
    graph.blocks.erase(kFalse);
    graph.blocks[kHeader].successors = {kTrue, kMerge};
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
    // A one-arm skip adds no lane to the region, so there the AND is accepted.
    graph.values[kKeptTrue] = boolean(kAnd, {kMask, kWild}, kTrue);
    graph.values[kResult].operands = {kKeptTrue, kFalseWord};
    graph.blocks.erase(kFalse);
    graph.blocks[kHeader].successors = {kTrue, kMerge};
    EXPECT_TRUE(admitted(graph));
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
    graph.live = {kResult, kFinal};
    graph.blocks[kOuter] = {{}, {kMask}, {kHeader, kEnd}, kOuterVote, kEnd, true};
    graph.blocks[kMerge] = {{kResult}, {kResult, kMask, kState}, {kEnd}, 0, 0, true};
    graph.blocks[kEnd] = {{kFinal}, {kFinal}, {}, 0, 0, false};
    graph.votes = {{kVote, kPredicate, kHeader, true}, {kOuterVote, kMask, kOuter, true}};
    EXPECT_EQ(prove_fragment_lane_selections(graph).size(), 2u);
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
}
}   // namespace
