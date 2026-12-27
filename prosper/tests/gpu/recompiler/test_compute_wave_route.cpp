// ADR 0028 migration step 3, analysis half: classify every cross-lane operation of a guest compute
// program and decide which route it may take on a host whose compute subgroup is narrower than the
// guest wave. CPU-only; nothing here dispatches.
//
// The programs are hand-assembled RDNA2 words (encodings cross-checked against the fixtures in
// test_rdna2_to_spirv.cpp and test_workgroup_uniformity.cpp), so the analysis is not graded on
// instructions it assembled itself. Route-selection arms that need a context the decoder cannot
// reach cheaply (a loop, a launch constraint) build the facts by hand instead.
#include "gpu/recompiler/compute_wave_route.hpp"

#include <algorithm>
#include <gtest/gtest.h>

#include <map>
#include <utility>
#include <vector>

#include "fixtures/wave64_exchange_fixture.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

using namespace prosper::gpu;

namespace {

constexpr uint32_t kEnd = 0xbf810000u;
constexpr uint32_t kCmpEqVcc = 0x7d840100u;        // v_cmp_eq_u32 vcc, v0, v0 (every lane)
constexpr uint32_t kBcnt1Vcc = 0xbe84106au;        // s_bcnt1_i32_b64 s4, vcc
constexpr uint32_t kBcnt1Exec = 0xbe84107eu;       // s_bcnt1_i32_b64 s4, exec
constexpr uint32_t kReadFirstLaneS20 =
    0x7e280500u;  // v_readfirstlane_b32 s20, v0 (per-wave value)
constexpr uint32_t kCmpEq0S20 = 0xbf061480u;       // s_cmp_eq_u32 0, s20
constexpr uint32_t kMovS20Zero = 0xbe940380u;      // s_mov_b32 s20, 0 (uniform constant)
constexpr uint32_t kBranchScc1Over2 = 0xbf850002u; // s_cbranch_scc1 +2

ComputeWaveOpFacts analyze(const std::vector<uint32_t>& code) {
    std::vector<Rdna2Inst> ins;
    EXPECT_EQ(rdna2_walk(code.data(), code.size(), ins), code.size())
        << "fixture must decode fully";
    return analyze_compute_wave_ops(ins, code.data(), code.size());
}

ComputeWaveHost nvidia(uint32_t local_x = 64) {
    ComputeWaveHost host;
    host.guest_wave = 64;
    host.host_subgroup_min = host.host_subgroup_max = 32;
    host.local_x = local_x;
    host.max_shared_bytes = 32768;
    host.max_workgroup_invocations = 1024;
    return host;
}

// A ballot popcount of the whole wave, guarded by a branch on `condition_words`. The guard is
// `s_cbranch_scc1 +2`, so the two instructions it skips (the compare and the popcount) are the
// region.
std::vector<uint32_t> guarded_ballot(uint32_t scalar_definition) {
    return {scalar_definition, kCmpEq0S20, kBranchScc1Over2, kCmpEqVcc, kBcnt1Vcc, kEnd};
}

}  // namespace

TEST(ComputeWaveRoute, ProgramWithoutCrossLaneOperationIsWidthIndependent) {
    const auto facts = analyze({0x7e020287u /* v_mov_b32 v1, 7 */, kEnd});
    ASSERT_TRUE(facts.analyzed);
    EXPECT_TRUE(facts.ops.empty());
    const auto decision = select_compute_wave_route(facts, nvidia());
    EXPECT_EQ(decision.route, ComputeWaveRoute::WidthIndependent);
    EXPECT_STREQ(decision.reason, "no-cross-lane-op");
}

TEST(ComputeWaveRoute, UniformBallotIsExchangeAdmissible) {
    // v_cmp vcc ; s_bcnt1 s4, vcc ; s_endpgm: a ballot popcount at the top level, EXEC untouched.
    const auto facts = analyze({kCmpEqVcc, kBcnt1Vcc, kEnd});
    ASSERT_EQ(facts.ops.size(), 1u);
    EXPECT_EQ(facts.ops[0].kind, ComputeCrossLaneKind::Ballot);
    EXPECT_EQ(facts.ops[0].context, ComputeWaveContext::TopLevel);
    EXPECT_TRUE(facts.ops[0].exec_full);
    EXPECT_EQ(facts.count[static_cast<size_t>(ComputeCrossLaneKind::Ballot)], 1u);

    const auto decision = select_compute_wave_route(facts, nvidia());
    EXPECT_EQ(decision.route, ComputeWaveRoute::WorkgroupExchange);
    EXPECT_STREQ(decision.reason, "cross-lane-in-uniform-flow");
    EXPECT_EQ(decision.cross_lane_ops, 1u);
    EXPECT_EQ(decision.exchange_scratch_bytes, 528u)
        << "two 64-lane planes + wave result + 3 control slots";
}

TEST(ComputeWaveRoute, ReadLaneAndMbcntAreInventoried) {
    const auto facts = analyze({0xd7600006u, 0x00010b1fu /* v_readlane s6, v31, 5 */, 0xd7650001u,
                                0x0001007eu /* v_mbcnt_lo v1, exec_lo, 0 */, kEnd});
    ASSERT_EQ(facts.ops.size(), 2u);
    EXPECT_EQ(facts.ops[0].kind, ComputeCrossLaneKind::ReadLane);
    EXPECT_EQ(facts.ops[1].kind, ComputeCrossLaneKind::Mbcnt);
    EXPECT_EQ(select_compute_wave_route(facts, nvidia()).route,
              ComputeWaveRoute::WorkgroupExchange);
}

TEST(ComputeWaveRoute, MbcntOverAllOnesIsALaneIndexNotACrossLaneOperation) {
    // `v_mbcnt_lo_u32_b32 v2, -1, 0` is the lane id: exact one lane per invocation.
    const auto facts = analyze({0xd7650002u, 0x000100c1u, kEnd});
    EXPECT_TRUE(facts.ops.empty());
}

TEST(ComputeWaveRoute, ReadFirstLaneIsInventoried) {
    const auto facts = analyze({kReadFirstLaneS20, kEnd});
    ASSERT_EQ(facts.ops.size(), 1u);
    EXPECT_EQ(facts.ops[0].kind, ComputeCrossLaneKind::ReadFirstLane);
}

TEST(ComputeWaveRoute, ExecWrittenBeforeAnOperationIsRecorded) {
    // s_and_saveexec_b64 s[8:9], vcc narrows EXEC; the popcount after it no longer has a full EXEC.
    const auto facts =
        analyze({kCmpEqVcc, 0xbe88246au /* s_and_saveexec_b64 s[8:9], vcc */, kBcnt1Exec, kEnd});
    ASSERT_EQ(facts.ops.size(), 2u) << "the saveexec is itself a mask-SCC site";
    EXPECT_EQ(facts.ops[1].kind, ComputeCrossLaneKind::Ballot);
    EXPECT_FALSE(facts.ops[1].exec_full);
}

TEST(ComputeWaveRoute, BallotUnderAProvenUniformBranchStaysAdmissibleInAMultiWaveWorkgroup) {
    // Positive arm for the mutation below: the branch condition is built from a constant, so every
    // wave of the workgroup decides it identically and the region cannot make a barrier divergent.
    const auto facts = analyze(guarded_ballot(kMovS20Zero));
    ASSERT_EQ(facts.ops.size(), 1u);
    EXPECT_EQ(facts.ops[0].context, ComputeWaveContext::UniformRegion);
    const auto decision = select_compute_wave_route(facts, nvidia(128));
    EXPECT_EQ(decision.route, ComputeWaveRoute::WorkgroupExchange) << decision.reason;
}

TEST(ComputeWaveRoute, MutationBallotUnderADivergentBranchIsNotExchangeAdmissible) {
    // Same ballot, same region; only the branch condition changes to a per-wave value
    // (v_readfirstlane of lane data differs between the waves of a workgroup). A scratch vote's
    // barriers would then be reached by some waves and not others, so exchange is NOT exact.
    const auto facts = analyze(guarded_ballot(kReadFirstLaneS20));
    ASSERT_EQ(facts.ops.size(), 2u)
        << "the readfirstlane that feeds the branch is itself an operation";
    const auto ballot = facts.ops[1];
    EXPECT_EQ(ballot.kind, ComputeCrossLaneKind::Ballot);
    EXPECT_EQ(ballot.context, ComputeWaveContext::UnprovenRegion);

    const auto decision = select_compute_wave_route(facts, nvidia(128));
    EXPECT_EQ(decision.route, ComputeWaveRoute::NeedsNLanes);
    EXPECT_STREQ(decision.reason, "cross-lane-in-nonuniform-region");
    EXPECT_EQ(decision.blocker_pc, ballot.pc);
    EXPECT_EQ(decision.blocker_kind, ComputeCrossLaneKind::Ballot);
}

TEST(ComputeWaveRoute, SingleWaveWorkgroupMakesEveryScalarBranchWorkgroupUniform) {
    // The identical divergent-looking program in a 64-invocation workgroup has one guest wave, and
    // a scalar branch cannot split one wave. Only the launch shape differs from the mutation arm.
    const auto facts = analyze(guarded_ballot(kReadFirstLaneS20));
    EXPECT_EQ(select_compute_wave_route(facts, nvidia(64)).route,
              ComputeWaveRoute::WorkgroupExchange);
}

TEST(ComputeWaveRoute, BackwardBranchNoLoopModelCoversIsRefusedNotAdmitted) {
    // An unconditional backward s_branch around a ballot: no loop shape covers it, so nothing can be
    // proved about where the operation sits, whatever the workgroup size.
    const std::vector<uint32_t> code = {kCmpEqVcc, kBcnt1Vcc, 0xbf82fffdu /* s_branch -3 */, kEnd};
    const auto facts = analyze(code);
    ASSERT_FALSE(facts.ops.empty());
    EXPECT_TRUE(facts.control_flow_unmodelled);
    const auto decision = select_compute_wave_route(facts, nvidia(64));
    EXPECT_EQ(decision.route, ComputeWaveRoute::Refused);
    EXPECT_STREQ(decision.reason, "control-flow-unmodelled");
}

// ---- hand-built facts: contexts and constraints constructed outside the analysis ----

namespace {
ComputeWaveOpFacts one_op(ComputeCrossLaneKind kind, ComputeWaveContext context,
                          uint32_t native_lanes = 0) {
    ComputeWaveOpFacts facts;
    facts.analyzed = true;
    ComputeCrossLaneOp op;
    op.pc = 7;
    op.kind = kind;
    op.context = context;
    op.native_lanes = native_lanes;
    facts.ops.push_back(op);
    ++facts.count[static_cast<size_t>(kind)];
    return facts;
}
}   // namespace

TEST(ComputeWaveRoute, LoopedCrossLaneOperationNeedsNLanes) {
    const auto decision = select_compute_wave_route(
        one_op(ComputeCrossLaneKind::ReadLane, ComputeWaveContext::Loop), nvidia(64));
    EXPECT_EQ(decision.route, ComputeWaveRoute::NeedsNLanes);
    EXPECT_STREQ(decision.reason, "cross-lane-in-loop");
    EXPECT_EQ(decision.blocker_pc, 7u);
}

TEST(ComputeWaveRoute, NativeHostNeverAnalyses) {
    ComputeWaveHost host = nvidia();
    host.host_subgroup_min = host.host_subgroup_max = 64;
    EXPECT_EQ(select_compute_wave_route(
                  one_op(ComputeCrossLaneKind::ReadLane, ComputeWaveContext::Loop), host)
                  .route,
              ComputeWaveRoute::Native);
    host = nvidia();
    host.native_contract = true;
    EXPECT_EQ(select_compute_wave_route(
                  one_op(ComputeCrossLaneKind::Ballot, ComputeWaveContext::Loop), host)
                  .route,
              ComputeWaveRoute::Native);
}

TEST(ComputeWaveRoute, NoFactsIsUnanalyzedNeverWidthIndependent) {
    const auto decision = select_compute_wave_route(ComputeWaveOpFacts{}, nvidia());
    EXPECT_EQ(decision.route, ComputeWaveRoute::Refused);
    EXPECT_STREQ(decision.reason, "unanalyzed");
}

TEST(ComputeWaveRoute, WorkgroupMustHoldWholeGuestWaves) {
    const auto facts = one_op(ComputeCrossLaneKind::Ballot, ComputeWaveContext::TopLevel);
    EXPECT_STREQ(select_compute_wave_route(facts, nvidia(96)).reason,
                 "workgroup-not-guest-wave-multiple");
    EXPECT_STREQ(select_compute_wave_route(facts, nvidia(32)).reason,
                 "workgroup-not-guest-wave-multiple");
    EXPECT_EQ(select_compute_wave_route(facts, nvidia(256)).route,
              ComputeWaveRoute::WorkgroupExchange);
}

TEST(ComputeWaveRoute, SubgroupMustDivideTheGuestWave) {
    ComputeWaveHost host = nvidia();
    host.host_subgroup_min = host.host_subgroup_max = 24;
    EXPECT_STREQ(select_compute_wave_route(
                     one_op(ComputeCrossLaneKind::Ballot, ComputeWaveContext::TopLevel), host)
                     .reason,
                 "subgroup-does-not-divide-guest-wave");
}

TEST(ComputeWaveRoute, SharedMemoryBudgetIncludesTheGuestsOwnLds) {
    const auto facts = one_op(ComputeCrossLaneKind::Ballot, ComputeWaveContext::TopLevel);
    ComputeWaveHost host = nvidia();
    host.max_shared_bytes = 16384;
    host.guest_lds_bytes = 16384 - 528;   // exactly fits the 528-byte upper bound for one wave
    EXPECT_EQ(select_compute_wave_route(facts, host).route, ComputeWaveRoute::WorkgroupExchange);
    host.guest_lds_bytes += 4;
    const auto over = select_compute_wave_route(facts, host);
    EXPECT_EQ(over.route, ComputeWaveRoute::Refused);
    EXPECT_STREQ(over.reason, "shared-memory-budget");
    host.max_shared_bytes = 0;
    EXPECT_STREQ(select_compute_wave_route(facts, host).reason, "shared-memory-limit-unknown");
}

TEST(ComputeWaveRoute, ExchangeScratchIsTheUpperBoundOverBothLoweringFamilies) {
    // Dispatcher: two per-lane planes over the padded wave count + one result slot per wave + 3.
    // Scratch votes: one slot per invocation + one result slot per wave. The bound is the larger.
    EXPECT_EQ(compute_exchange_scratch_bytes(64, 64), (2u * 64u + 1u + 3u) * 4u);
    EXPECT_EQ(compute_exchange_scratch_bytes(128, 64), (2u * 128u + 2u + 3u) * 4u);
    EXPECT_EQ(compute_exchange_scratch_bytes(96, 64), (2u * 128u + 2u + 3u) * 4u)
        << "a partial last wave pads";
    EXPECT_EQ(compute_exchange_scratch_bytes(64, 32), (2u * 64u + 2u + 3u) * 4u);
    EXPECT_GE(compute_exchange_scratch_bytes(64, 64), (64u + 1u) * 4u)
        << "never below the vote helpers' array";
}

TEST(ComputeWaveRoute, PartialWorkgroupAndDeviceLimitRefuse) {
    const auto facts = one_op(ComputeCrossLaneKind::Ballot, ComputeWaveContext::TopLevel);
    ComputeWaveHost host = nvidia();
    host.partial_workgroup = true;
    EXPECT_STREQ(select_compute_wave_route(facts, host).reason, "partial-workgroup-barrier");
    host = nvidia(2048);
    EXPECT_STREQ(select_compute_wave_route(facts, host).reason, "workgroup-exceeds-device-limit");
}

TEST(ComputeWaveRoute, ShuffleOnlyOperationsNeedASubgroupThatHoldsTheirDomain) {
    // A quad shuffle (4 lanes) is exact inside a 32-lane subgroup; a row shuffle (16) is not
    // inside an 8-lane one, and there is no exchange form to fall back on: visible refusal.
    const auto quad = one_op(ComputeCrossLaneKind::Dpp, ComputeWaveContext::TopLevel, 4);
    const auto row = one_op(ComputeCrossLaneKind::Dpp, ComputeWaveContext::TopLevel, 16);
    EXPECT_EQ(select_compute_wave_route(quad, nvidia()).route, ComputeWaveRoute::Native);
    EXPECT_STREQ(select_compute_wave_route(quad, nvidia()).reason,
                 "cross-lane-within-host-subgroup");
    ComputeWaveHost lavapipe = nvidia();
    lavapipe.host_subgroup_min = lavapipe.host_subgroup_max = 8;
    const auto refused = select_compute_wave_route(row, lavapipe);
    EXPECT_EQ(refused.route, ComputeWaveRoute::Refused);
    EXPECT_STREQ(refused.reason, "exchange-lowering-unavailable");
    EXPECT_EQ(refused.blocker_kind, ComputeCrossLaneKind::Dpp);
    // permlanex16 needs a 32-lane row pair: fine on 32, refused on 16.
    const auto x16 = one_op(ComputeCrossLaneKind::PermLane, ComputeWaveContext::TopLevel, 32);
    EXPECT_EQ(select_compute_wave_route(x16, nvidia()).route, ComputeWaveRoute::Native);
    lavapipe.host_subgroup_min = lavapipe.host_subgroup_max = 16;
    EXPECT_EQ(select_compute_wave_route(x16, lavapipe).route, ComputeWaveRoute::Refused);
}

TEST(ComputeWaveRoute, WaveCollectiveCounterHasNoExchangeForm) {
    const auto decision = select_compute_wave_route(
        one_op(ComputeCrossLaneKind::DsAppend, ComputeWaveContext::TopLevel), nvidia());
    EXPECT_EQ(decision.route, ComputeWaveRoute::Refused);
    EXPECT_STREQ(decision.reason, "exchange-lowering-unavailable");
}

TEST(ComputeWaveRoute, PermLaneIsRecognisedFromEncodings) {
    // v_permlane16 / permlanex16 (VOP3 0x377 / 0x378): operands are irrelevant to the inventory.
    const auto facts = analyze({0xd7770001u, 0x00000100u, 0xd7780002u, 0x00000100u, kEnd});
    ASSERT_EQ(facts.ops.size(), 2u);
    EXPECT_EQ(facts.ops[0].kind, ComputeCrossLaneKind::PermLane);
    EXPECT_EQ(facts.ops[0].native_lanes, 16u);
    EXPECT_EQ(facts.ops[1].native_lanes, 32u);
}

TEST(ComputeWaveRoute, LaunchRefusalIsTheSameFunctionTheBackendApplies) {
    ComputeWaveHost host = nvidia();
    EXPECT_EQ(compute_exchange_launch_refusal(host), nullptr);
    host.partial_workgroup = true;
    EXPECT_STREQ(compute_exchange_launch_refusal(host), "partial-workgroup-barrier");
    host = nvidia(192);
    host.max_workgroup_invocations = 128;
    EXPECT_STREQ(compute_exchange_launch_refusal(host), "workgroup-exceeds-device-limit");
    host = nvidia();
    host.guest_lds_bytes = 32768;
    EXPECT_STREQ(compute_exchange_launch_refusal(host), "shared-memory-budget");
}

// ---- decoded arms for every inventory path (each is red if its detection is deleted) ----

namespace {
bool has_kind(const ComputeWaveOpFacts& f, ComputeCrossLaneKind k) {
    return f.count[static_cast<size_t>(k)] != 0;
}
}   // namespace

TEST(ComputeWaveRoute, AWholeWaveSccVoteIsNotWidthIndependent) {
    // v_cmp vcc ; s_cmp_lg_u64 vcc, 0 ; s_cbranch_scc1 +1: SCC reads the whole wave's mask.
    const auto facts = analyze({kCmpEqVcc, 0xbf13806au, 0xbf850001u, 0x7e020287u, kEnd});
    EXPECT_TRUE(has_kind(facts, ComputeCrossLaneKind::MaskScc));
    EXPECT_NE(select_compute_wave_route(facts, nvidia()).route, ComputeWaveRoute::WidthIndependent);
}

TEST(ComputeWaveRoute, ASaveExecSccVoteIsNotWidthIndependent) {
    const auto facts = analyze({kCmpEqVcc, 0xbe88246au /* s_and_saveexec_b64 s[8:9], vcc */,
                                0xbf840001u, 0x7e020287u, 0xbefe0408u, kEnd});
    EXPECT_TRUE(has_kind(facts, ComputeCrossLaneKind::MaskScc));
}

TEST(ComputeWaveRoute, ASixtyFourBitMaskAndIsAMaskScc) {
    // s_and_b64 s[4:5], vcc, exec -> SCC = (result != 0)
    const auto facts = analyze({kCmpEqVcc, 0x87847e6au, kEnd});
    EXPECT_TRUE(has_kind(facts, ComputeCrossLaneKind::MaskScc));
}

TEST(ComputeWaveRoute, WriteLaneWithADynamicSelectorIsInventoriedAndRefused) {
    const auto dynamic = analyze({0xd7610001u, 0x00000602u /* v_writelane v1, s2, s3 */, kEnd});
    ASSERT_TRUE(has_kind(dynamic, ComputeCrossLaneKind::WriteLane));
    const auto decision = select_compute_wave_route(dynamic, nvidia());
    EXPECT_EQ(decision.route, ComputeWaveRoute::Refused);
    EXPECT_STREQ(decision.reason, "exchange-lowering-unavailable");
    // The inline-selector form is the lane-slot spill and crosses no lane.
    EXPECT_FALSE(has_kind(analyze({0xd7610001u, 0x00010a02u /* v_writelane v1, s2, 5 */, kEnd}),
                          ComputeCrossLaneKind::WriteLane));
}

TEST(ComputeWaveRoute, WaveSynchronousLdsIsNamedNotWidthIndependent) {
    // ds_write_b32 v0, v1 ; ds_read_b32 v2, v0 with no s_barrier between.
    const std::vector<uint32_t> synchronous = {0xd8340000u, 0x00000100u, 0xd8d80000u, 0x02000000u,
                                               kEnd};
    const auto facts = analyze(synchronous);
    ASSERT_TRUE(has_kind(facts, ComputeCrossLaneKind::LdsWaveSync));
    const auto decision = select_compute_wave_route(facts, nvidia());
    EXPECT_EQ(decision.route, ComputeWaveRoute::Refused);
    EXPECT_EQ(decision.blocker_kind, ComputeCrossLaneKind::LdsWaveSync);
    // A barrier between the store and the load makes it ordinary workgroup LDS.
    const std::vector<uint32_t> barriered = {0xd8340000u, 0x00000100u, 0xbf8a0000u,
                                             0xd8d80000u, 0x02000000u, kEnd};
    EXPECT_FALSE(has_kind(analyze(barriered), ComputeCrossLaneKind::LdsWaveSync));
}

TEST(ComputeWaveRoute, EveryDecodedKindIsInventoried) {
    EXPECT_TRUE(
        has_kind(analyze({kCmpEqVcc, 0xbf860001u /* s_cbranch_vccz +1 */, 0x7e020287u, kEnd}),
                 ComputeCrossLaneKind::WaveVote));
    EXPECT_TRUE(has_kind(analyze({0xbe841006u /* s_bcnt1_i32_b64 s4, s[6:7] */, kEnd}),
                         ComputeCrossLaneKind::MaskConsumer));
    EXPECT_TRUE(has_kind(analyze({0xdacc0000u, 0x02000100u /* ds_bpermute_b32 */, kEnd}),
                         ComputeCrossLaneKind::DsBpermute));
    EXPECT_TRUE(has_kind(analyze({0xd8f40000u, 0x01000000u /* ds_append */, kEnd}),
                         ComputeCrossLaneKind::DsAppend));
    EXPECT_TRUE(has_kind(analyze({0xdac80000u, 0x02000100u /* ds_permute_b32 */, kEnd}),
                         ComputeCrossLaneKind::DsPermute));
    const auto quad = analyze({0xd8d48000u, 0x02000000u /* ds_swizzle quad form */, kEnd});
    ASSERT_TRUE(has_kind(quad, ComputeCrossLaneKind::DsSwizzle));
    EXPECT_EQ(quad.ops[0].native_lanes, 4u);
    const auto group = analyze({0xd8d4001fu, 0x02000000u /* ds_swizzle group32 form */, kEnd});
    ASSERT_TRUE(has_kind(group, ComputeCrossLaneKind::DsSwizzle));
    EXPECT_EQ(group.ops[0].native_lanes, 32u);
    const auto rotate = analyze({0xd8d4c020u, 0x02000000u /* ds_swizzle rotate form */, kEnd});
    ASSERT_TRUE(has_kind(rotate, ComputeCrossLaneKind::DsSwizzle));
    EXPECT_EQ(rotate.ops[0].native_lanes, 32u);
}

TEST(ComputeWaveRoute, DppOperationsReportTheirShuffleDomain) {
    const auto quad = analyze({0x7e0202fau, 0xff00e400u /* v_mov_b32 v1, v0 quad_perm */, kEnd});
    ASSERT_TRUE(has_kind(quad, ComputeCrossLaneKind::Dpp));
    EXPECT_EQ(quad.ops[0].native_lanes, 4u);
    const auto row = analyze({0x7e0202fau, 0xff011100u /* v_mov_b32 v1, v0 row_shr:1 */, kEnd});
    ASSERT_TRUE(has_kind(row, ComputeCrossLaneKind::Dpp));
    EXPECT_EQ(row.ops[0].native_lanes, 16u);
}

TEST(ComputeWaveRoute, ADecodedCountedLoopPutsItsOperationInTheLoopContext) {
    // s_mov s0,4 ; loop: v_readlane s6,v1,5 ; s_sub s0,s0,1 ; s_cmp_lg s0,0 ; s_cbranch_scc1 loop
    const auto facts = analyze(
        {0xbe800384u, 0xd7600006u, 0x00010b01u, 0x80808100u, 0xbf078000u, 0xbf85fffbu, kEnd});
    ASSERT_EQ(facts.ops.size(), 1u);
    EXPECT_EQ(facts.ops[0].context, ComputeWaveContext::Loop);
    EXPECT_EQ(select_compute_wave_route(facts, nvidia()).route, ComputeWaveRoute::NeedsNLanes);
}

TEST(ComputeWaveRoute, AWaterfallLoopIsALoopEvenBesideARecognisedLoop) {
    // A counted loop, then a waterfall (readfirstlane ; s_andn2_b64 s[6:7],s[6:7],exec ; scc1 back).
    // Its trip count is per wave, so a barrier inside it diverges in a multi-wave workgroup.
    const std::vector<uint32_t> program = {0xbe800383u, 0x80808100u, 0xbf078000u,
                                           0xbf85fffdu,   // counted loop, 3 trips
                                           0x7e080500u, 0x8a867e06u, 0xbf85fffdu,   // waterfall
                                           kEnd};
    const auto facts = analyze(program);
    const ComputeCrossLaneOp* waterfall_op = nullptr;
    for (const auto& op : facts.ops)
        if (op.kind == ComputeCrossLaneKind::ReadFirstLane) waterfall_op = &op;
    ASSERT_NE(waterfall_op, nullptr);
    EXPECT_EQ(waterfall_op->context, ComputeWaveContext::Loop);
    EXPECT_NE(select_compute_wave_route(facts, nvidia(128)).route,
              ComputeWaveRoute::WorkgroupExchange);
}

TEST(ComputeWaveRoute, ABallotInTheElseArmOfADivergentBranchIsUnproven) {
    // cond = per-wave value ; scc0 -> else. then: v_mov ; s_branch merge. else: ballot. merge: end.
    const std::vector<uint32_t> program = {kReadFirstLaneS20,
                                           kCmpEq0S20,
                                           0xbf840002u /* s_cbranch_scc0 else (+2) */,
                                           0x7e020287u /* then: v_mov v1, 7 */,
                                           0xbf820002u /* s_branch merge (+2) */,
                                           kCmpEqVcc,
                                           kBcnt1Vcc,
                                           /* else */ kEnd};
    const auto facts = analyze(program);
    const ComputeCrossLaneOp* ballot = nullptr;
    for (const auto& op : facts.ops)
        if (op.kind == ComputeCrossLaneKind::Ballot) ballot = &op;
    ASSERT_NE(ballot, nullptr);
    EXPECT_EQ(ballot->context, ComputeWaveContext::UnprovenRegion)
        << "the else arm is inside the region";
}

// ---- the exchange retry (ADR 0028 route 3): compile-level arms; execution is in
// ---- test_wave64_exchange.cpp ----

namespace {
namespace fx = prosper::test::wave64_exchange;

// Bytes of Workgroup storage the module declares, summed over u32 arrays behind Workgroup variables.
uint32_t workgroup_array_bytes(const std::vector<uint32_t>& module) {
    std::map<uint32_t, uint32_t> constants, array_length, pointee;
    std::map<uint32_t, bool> workgroup_pointer;
    uint32_t total = 0;
    std::vector<std::pair<uint32_t, uint32_t>> variables;   // (pointer type, storage class)
    for (size_t i = 5; i < module.size();) {
        const uint32_t words = module[i] >> 16, op = module[i] & 0xffffu;
        if (!words || words > module.size() - i) return 0;
        if (op == 43 && words == 4) constants[module[i + 2]] = module[i + 3];   // OpConstant
        if (op == 28 && words == 4) array_length[module[i + 1]] = module[i + 3];   // OpTypeArray
        if (op == 32 && words == 4) {   // OpTypePointer
            workgroup_pointer[module[i + 1]] = module[i + 2] == 4u;
            pointee[module[i + 1]] = module[i + 3];
        }
        if (op == 59 && words >= 4)
            variables.push_back({module[i + 1], module[i + 3]});   // OpVariable
        i += words;
    }
    for (const auto& [pointer_type, storage_class] : variables) {
        if (storage_class != 4u || !workgroup_pointer[pointer_type]) continue;
        const auto length_id = array_length.find(pointee[pointer_type]);
        if (length_id == array_length.end()) continue;
        total += constants[length_id->second] * 4u;
    }
    return total;
}
}   // namespace

TEST(ComputeWaveExchange, ControlArmReadLaneInALoopNeedsASixtyFourLaneSubgroup) {
    // Route OFF: the structured loop path lowers v_readlane to a native shuffle, so the module
    // declares it needs a 64-lane subgroup -- the contract a 32-lane host cannot meet, and what
    // live_compute.cpp declines as `subgroup-too-narrow`. This arm is what the next one changes.
    const fx::Case c{128, fx::Trips::Constant3};
    const auto module = fx::compile(c, /*exchange_width=*/0);
    ASSERT_FALSE(module.empty());
    EXPECT_EQ(compute_spirv_min_subgroup_size(module), 64u);
    EXPECT_FALSE(compute_spirv_wave64_exchange(module));
}

TEST(ComputeWaveExchange, ReadLaneInALoopCompilesThroughTheDispatcherOnA32LaneHost) {
    for (auto trips : {fx::Trips::Constant3, fx::Trips::PerWave}) {
        const fx::Case c{128, trips};
        const auto module = fx::compile(c, /*exchange_width=*/32);
        ASSERT_FALSE(module.empty());
        EXPECT_LE(compute_spirv_min_subgroup_size(module), 32u) << "no longer needs 64 lanes";
        EXPECT_TRUE(compute_spirv_wave64_exchange(module));
        const uint32_t bytes = workgroup_array_bytes(module);
        EXPECT_GT(bytes, 0u) << "the exchange keeps its scratch in workgroup memory";
        EXPECT_LE(bytes, compute_exchange_scratch_bytes(128, 64))
            << "the route's budget is an upper bound of what the module actually declares";
    }
}

TEST(ComputeWaveExchange, TheSwitchIsInertWhereTheHostCoversTheGuestWave) {
    const fx::Case c{128, fx::Trips::Constant3};
    // A 64-lane host (width 64) needs nothing: the original module is returned untouched.
    const auto module = fx::compile(c, /*exchange_width=*/64);
    ASSERT_FALSE(module.empty());
    EXPECT_EQ(compute_spirv_min_subgroup_size(module), 64u);
    EXPECT_FALSE(compute_spirv_wave64_exchange(module));
}

TEST(ComputeWaveExchange, APartialWorkgroupKeepsTheRefusalVisibleAndAWholeExtentDoesNot) {
    // The condition that fires is the partial thread extent: the SAME exact-extent launch with a
    // whole number of workgroups retries, a partial one keeps the original module. The refusal lives
    // in the wrapper, so it cannot be bypassed by a compile that would otherwise accept a partial
    // extent under a validated dispatch.
    fx::Case whole{128, fx::Trips::Constant3};
    whole.threads = 128;   // exact_thread_extent set, extent == local size
    const auto exchanged = fx::compile(whole, 32);
    ASSERT_FALSE(exchanged.empty());
    EXPECT_TRUE(compute_spirv_wave64_exchange(exchanged)) << "a whole extent is retried";
    for (uint32_t threads : {100u, 1u}) {
        fx::Case partial{128, fx::Trips::Constant3};
        partial.threads = threads;
        const auto off = fx::compile(partial, 0);
        const auto on = fx::compile(partial, 32);
        ASSERT_FALSE(off.empty());
        EXPECT_EQ(on, off) << "threads=" << threads;
        EXPECT_FALSE(compute_spirv_wave64_exchange(on));
    }
}

TEST(ComputeWaveExchange, ANativeContractIsNeverRetriedByTheWrapper) {
    // native_subgroup_size != 0: one native subgroup IS one guest wave. The wrapper's own guard is
    // the only thing between this config and a retry (the forced compile no longer repeats it).
    fx::Case c{64, fx::Trips::Constant3};
    const auto p = fx::program(c);
    const auto rt = fx::resources(c);
    ComputeShaderConfig cfg;
    cfg.local_x = 64;
    cfg.wave_size = 64;
    cfg.threads_x = 64;
    cfg.native_subgroup_size = 64;
    cfg.wave64_exchange_width = 32;
    const auto module = recompile_compute(p.data(), p.size(), &rt, cfg,
                                          {RecompileDiagnosticStage::Compute, 0x5029u});
    ASSERT_FALSE(module.empty());
    EXPECT_FALSE(compute_spirv_wave64_exchange(module));
}

TEST(ComputeWaveExchange, ABallotOrMbcntInTheLoopIsNotChangedByTheSwitch) {
    // Beside the loop's readlane these shapes are refused by the ordinary recompile today (empty
    // module, no module to retry) or compile without a 64-lane requirement. Either way the switch
    // must leave the result byte-identical: the retry only replaces a module that needs a wider
    // subgroup, and there is none here.
    for (auto extra : {fx::Extra::Ballot, fx::Extra::Mbcnt}) {
        fx::Case c{128, fx::Trips::Constant3};
        c.extra = extra;
        const auto off = fx::compile(c, 0);
        EXPECT_EQ(fx::compile(c, 32), off) << static_cast<int>(extra);
        if (!off.empty()) EXPECT_LE(compute_spirv_min_subgroup_size(off), 32u);
    }
}

TEST(ComputeWaveExchange, ASourceLaneAboveThirtyOneAndAnSgprSelectorStillRetry) {
    for (bool sgpr : {false, true}) {
        fx::Case c{128, fx::Trips::Constant3};
        c.lane = 40;
        c.sgpr_lane = sgpr;
        EXPECT_EQ(compute_spirv_min_subgroup_size(fx::compile(c, 0)), 64u) << sgpr;
        EXPECT_TRUE(compute_spirv_wave64_exchange(fx::compile(c, 32))) << sgpr;
    }
}

TEST(ComputeWaveRoute, EveryLdsFamilyTheEmitterDecodesCountsAsWaveSynchronousLds) {
    // (store, load) pairs with NO s_barrier between: the load reads what another lane of the same
    // guest wave stored. Wide forms, D16, addtid and returning atomics are all in the table.
    struct Pair {
        const char* name;
        std::vector<uint32_t> store, load;
    };
    const std::vector<Pair> pairs = {
        {"b128", {0xdb7c0000u, 0x00000100u}, {0xdbfc0000u, 0x05000000u}},
        {"b96", {0xdb780000u, 0x00000100u}, {0xdbf80000u, 0x05000000u}},
        {"d16", {0xda800000u, 0x00000100u}, {0xda900000u, 0x02000000u}},
        {"addtid", {0xdac00000u, 0x00000100u}, {0xdac40000u, 0x02000000u}},
        {"b32-then-returning-atomic", {0xd8340000u, 0x00000100u}, {0xd8b40000u, 0x02000100u}},
        {"returning-atomic-pair", {0xd8800000u, 0x02000100u}, {0xd8b40000u, 0x02000100u}},
    };
    for (const auto& p : pairs) {
        std::vector<uint32_t> program = p.store;
        program.insert(program.end(), p.load.begin(), p.load.end());
        program.push_back(kEnd);
        EXPECT_TRUE(has_kind(analyze(program), ComputeCrossLaneKind::LdsWaveSync)) << p.name;
        // The same program with a barrier between the two is ordinary workgroup LDS.
        std::vector<uint32_t> barriered = p.store;
        barriered.push_back(0xbf8a0000u);
        barriered.insert(barriered.end(), p.load.begin(), p.load.end());
        barriered.push_back(kEnd);
        EXPECT_FALSE(has_kind(analyze(barriered), ComputeCrossLaneKind::LdsWaveSync)) << p.name;
    }
}

TEST(ComputeWaveRoute, AWideLdsStoreAndLoadWithoutABarrierIsNotWidthIndependent) {
    // ds_write_b128 v0, v[1:4] ; ds_read_b128 v[5:8], v0
    const auto facts = analyze({0xdb7c0000u, 0x00000100u, 0xdbfc0000u, 0x05000000u, kEnd});
    const auto decision = select_compute_wave_route(facts, nvidia());
    EXPECT_NE(decision.route, ComputeWaveRoute::WidthIndependent);
    EXPECT_EQ(decision.blocker_kind, ComputeCrossLaneKind::LdsWaveSync);
}

TEST(ComputeWaveRoute, ASaveExecWithAnSgprSourceIsAMaskSite) {
    // s_and_saveexec_b64 s[8:9], s[10:11] writes EXEC implicitly.
    EXPECT_TRUE(has_kind(analyze({0xbe88240au, kEnd}), ComputeCrossLaneKind::MaskScc));
}

// The guest's lockstep puts every lane's store before any lane's load. Host subgroups narrower than
// the wave do not, so the portable dispatcher begins a block, and with it passes a workgroup
// barrier, between the two. Kena's temporal upscaler read stale words of the other half wave.
TEST(ComputeWaveRoute, APortableDispatcherSeparatesAStoreFromAnotherLanesLoad) {
    const auto cases = [](const std::vector<uint32_t>& ds, uint32_t native) {
        ComputeShaderConfig config;
        config.lds_bytes = 1024;
        config.force_exchange_dispatcher = true;
        config.native_subgroup_size = native;
        std::vector<uint32_t> code = ds;
        code.push_back(kEnd);
        const auto module = recompile_compute(code.data(), code.size(), nullptr, config);
        EXPECT_FALSE(module.empty());
        size_t most = 0;
        for (size_t at = 5; at < module.size() && (module[at] >> 16); at += module[at] >> 16)
            if ((module[at] & 0xffffu) == 251)
                most = std::max<size_t>(most, (module[at] >> 16) - 3);
        return most / 2;   // (literal, label) pairs of the widest OpSwitch
    };
    const std::vector<uint32_t> store{0xd8340000u, 0x00000100u}, load{0xd8d80000u, 0x02000000u};
    const auto join = [](std::vector<uint32_t> a, const std::vector<uint32_t>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    const size_t alone = cases(store, 0);
    EXPECT_EQ(cases(join(store, store), 0), alone);
    EXPECT_EQ(cases(join(load, load), 0), alone);
    EXPECT_EQ(cases(join(store, load), 0), alone + 1);
    EXPECT_EQ(cases(join(load, store), 0), alone + 1);
    EXPECT_EQ(cases(join(join(store, load), load), 0), alone + 1);   // one boundary serves both
    EXPECT_EQ(cases(join(store, load), 64),
              cases(store, 64));   // a native 64-lane wave is in lockstep
}
