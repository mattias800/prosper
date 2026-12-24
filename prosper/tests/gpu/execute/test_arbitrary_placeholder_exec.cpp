// A real exact64 dispatch must preserve the initialized low half and arbitrary old high half.
#include <cstdint>
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/dispatcher/validity_source.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/dispatch_validity.hpp"
#include "fixtures/inactive_compute_word.hpp"
#include "fixtures/render_runner.h"
#include "fixtures/two_arm_reads.hpp"
#include "shared/live/live_compute.hpp"
#include <gtest/gtest.h>
#include <memory>
#include <vector>

namespace fixture = prosper::test::arbitrary_placeholder;
namespace live = prosper::frontend;
using namespace prosper::gpu;

namespace {
// `resources`: the output buffer at binding 3 is `output`, whatever else the program reads.
void execute_with(const fixture::Words& code, const fixture::Words& expected,
                  const fixture::Words& output, const ShaderResourceTable& resources,
                  uint64_t address, const ComputeShaderConfig& launch) {
    ASSERT_TRUE(prosper::test::render_vk_ctx().ok);
    const auto shared = shared_vulkan_context();
    ASSERT_TRUE(shared.valid());
    if (select_native_compute_subgroup_size(shared, launch, false, false) != 64)
        GTEST_SKIP() << "enabled exact64 subgroup contract unavailable";
    live::execute_live_compute_items({});
    const auto device = live::live_compute_storage_image_device();
    ASSERT_TRUE(device.initialized);
    ASSERT_TRUE(device.adopted);
    ComputeItem item;
    item.code_addr = address;
    item.spirv = recompile_compute(code.data(), code.size(), &resources, launch,
                                   {RecompileDiagnosticStage::Compute, item.code_addr});
    ASSERT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(item.code_addr);
    item.required_subgroup_size = 64;
    item.resources = std::make_shared<ShaderResourceTable>(resources);
    item.user_sgprs = launch.user_sgprs;
    item.recompile_config_available = true;
    item.recompile_config = launch;
    item.launch.local_x = item.launch.threads_x = 64;
    item.launch.local_y = item.launch.local_z = item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    const auto cpu = live::live_compute_cpu_fill_dispatches();
    ASSERT_TRUE(live::execute_live_compute_items({item}));
    EXPECT_EQ(live::live_compute_cpu_fill_dispatches(), cpu);
    EXPECT_EQ(output, expected);
}

void execute(const fixture::Words& code, const fixture::Words& expected, uint64_t address,
             const ComputeShaderConfig& launch = fixture::config()) {
    fixture::Words output(64, 0xdeadbeefu);
    execute_with(code, expected, output, fixture::table(reinterpret_cast<uint64_t>(output.data())),
                 address, launch);
}
} // namespace

TEST(ArbitraryPlaceholderGpu, TheActualWaveKeepsBothHalvesOfTheRetainedValue) {
    execute(fixture::narrowed_writer(), fixture::expected(true), 0x5497b00200ull);
}

TEST(ArbitraryPlaceholderGpu, AComputeLoopOverwritesOnlyItsCurrentLanes) {
    namespace compute = prosper::test::inactive_compute_word;
    ASSERT_TRUE(prosper::test::render_vk_ctx().ok);
    const auto shared = shared_vulkan_context();
    ASSERT_TRUE(shared.valid());
    const auto launch = compute::launch();
    if (select_native_compute_subgroup_size(shared, launch, false, false) != 64)
        GTEST_SKIP() << "enabled exact64 subgroup contract unavailable";
    live::execute_live_compute_items({});
    ASSERT_TRUE(live::live_compute_storage_image_device().adopted);
    const auto code = compute::program();
    for (uint32_t seed : {7u, 13u}) {
        auto input = compute::input(seed);
        std::vector<uint32_t> output(64, 0xdeadbeefu);
        const auto resources = compute::resources(reinterpret_cast<uint64_t>(input.data()),
                                                  reinterpret_cast<uint64_t>(output.data()));
        ComputeItem item;
        item.code_addr = 0x5523c100u + seed;
        item.spirv = recompile_compute(code.data(), code.size(), &resources, launch,
                                       {RecompileDiagnosticStage::Compute, item.code_addr});
        ASSERT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(item.code_addr);
        item.required_subgroup_size = 64;
        item.resources = std::make_shared<ShaderResourceTable>(resources);
        item.user_sgprs = launch.user_sgprs;
        item.recompile_config_available = true;
        item.recompile_config = launch;
        item.launch.local_x = item.launch.threads_x = 64;
        item.launch.local_y = item.launch.local_z = item.launch.threads_y = item.launch.threads_z =
            1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        const auto cpu_fills = live::live_compute_cpu_fill_dispatches();
        ASSERT_TRUE(live::execute_live_compute_items({item}));
        EXPECT_EQ(live::live_compute_cpu_fill_dispatches(), cpu_fills);
        EXPECT_EQ(output, compute::expected(seed));
    }
}

TEST(ArbitraryPlaceholderGpu, CmpxKeepsExactlyOneLogicalLaneActive) {
    execute(fixture::cmpx_predicate(), fixture::cmpx_expected(), 0x5497b00600ull);
}

TEST(ArbitraryPlaceholderGpu, TheScalarPairLoopKeepsTheCurrentValueInBothHalves) {
    execute(fixture::scalar_loop_relay(), fixture::Words(64, 22), 0x5497b00700ull);
}

TEST(ArbitraryPlaceholderGpu, AReadfirstPublishesTheFirstActiveLanesValue) {
    execute(fixture::readfirst_straight_relay(), fixture::cmpx_expected(), 0x5497b00c00ull);
    execute(fixture::readfirst_loop_relay(), fixture::Words(64, 7), 0x5497b00c01ull);
}

TEST(ArbitraryPlaceholderGpu, AnUnloadedDataReadAfterThePredicateStillStoresEveryLane) {
    execute(fixture::data_after_predicate(), fixture::Words(64, 0), 0x5497b01000ull);
}

TEST(ArbitraryPlaceholderGpu, AnUnloadedReadlaneResultPublishesTheSameValueAcrossTheWave) {
    execute(fixture::readlane_relay(), fixture::expected(false), 0x5497b01100ull);
}

TEST(ArbitraryPlaceholderGpu, AnUnloadedImplicitScalarCompareKeepsTheSameWaveBranch) {
    execute(fixture::implicit_compare_after_predicate(), fixture::Words(64, 22), 0x5497b01300ull);
}

TEST(ArbitraryPlaceholderGpu, AnActuallyWrittenUnloadedSpillKeepsTheSameWordAcrossTheWave) {
    execute(fixture::written_unloaded_spill(), fixture::Words(64, 0), 0x5497b01600ull);
}

TEST(ArbitraryPlaceholderGpu, AProvidedAddtidStoreKeepsItsRealLdsData) {
    auto launch = fixture::config();
    launch.user_sgprs[0] = 13;
    launch.lds_bytes = 256;
    execute(fixture::addtid_after_writelane(false), fixture::Words(64, 7), 0x5497b02200ull, launch);
}

TEST(ArbitraryPlaceholderGpu, ARelativeBankCannotHideALostProvidedCandidate) {
    const auto words = fixture::relative_after_writelane();
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.user_sgprs[0] = 13;
    launch.user_sgprs[4] = 1;
    constexpr uint64_t address = 0x5497b03300ull;
    auto expected = fixture::Words(64, 7);
    expected[0] = 13;
    execute(words, expected, address, launch);
}

TEST(ArbitraryPlaceholderGpu, AProvidedRelativeBankRetainsTheRuntimeSelectedValue) {
    auto launch = fixture::config();
    launch.user_sgprs[4] = 1;
    execute(fixture::relative_after_writelane(false), fixture::Words(64, 7), 0x5497b03400ull,
            launch);
}

TEST(ArbitraryPlaceholderGpu, AnUnloadedRelativeCandidateKeepsItsConsistentValue) {
    auto launch = fixture::config();
    launch.user_sgprs[4] = 1;
    execute(fixture::relative_after_writelane(false, false), fixture::Words(64, 0), 0x5497b03500ull,
            launch);
}

TEST(ArbitraryPlaceholderGpu, AnEarlyAddtidStoreCannotReplaceAWritelaneValueWithZero) {
    const auto words = fixture::addtid_after_writelane();
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.user_sgprs[0] = 13;
    launch.lds_bytes = 256;
    constexpr uint64_t address = 0x5497b02300ull;
    // WRITELANE leaves the other 63 lanes alone; test_arbitrary_placeholder_policy covers the loss.
    fixture::Words expected(64, 7);
    expected[0] = 13;
    execute(words, expected, address, launch);
}

TEST(ArbitraryPlaceholderGpu, APartialWriteKeepsTheProvidedInactiveLanes) {
    execute(fixture::partial_old_after_writelane(false), fixture::partial_old_expected(),
            0x5497b02500ull);
}

TEST(ArbitraryPlaceholderGpu, APartialWriteCannotInventTheLostInactiveDestination) {
    const auto words = fixture::partial_old_after_writelane();
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.user_sgprs[0] = 13;
    constexpr uint64_t address = 0x5497b02600ull;
    execute(words, fixture::partial_old_expected(), address, launch);
}

TEST(ArbitraryPlaceholderGpu, AnAliasedBankDestinationCannotInventItsLostSource) {
    const auto words = fixture::relative_after_writelane(true, true, true);
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.user_sgprs[0] = 13;
    launch.user_sgprs[4] = 1;
    constexpr uint64_t address = 0x5497b03700ull;
    auto expected = fixture::Words(64, 7);
    expected[0] = 13;
    execute(words, expected, address, launch);
}

TEST(ArbitraryPlaceholderGpu, AnAliasedProvidedBankWordRetainsItsValue) {
    auto launch = fixture::config();
    launch.user_sgprs[4] = 1;
    execute(fixture::relative_after_writelane(false, true, true), fixture::Words(64, 7),
            0x5497b03a00ull, launch);
}

TEST(ArbitraryPlaceholderGpu, AnAliasedUnloadedBankWordRetainsItsPlaceholder) {
    auto launch = fixture::config();
    launch.user_sgprs[4] = 1;
    execute(fixture::relative_after_writelane(false, false, true), fixture::Words(64, 0),
            0x5497b03b00ull, launch);
}

TEST(ArbitraryPlaceholderGpu, AProvidedHighWordControlsExecThroughScc) {
    for (uint32_t high : {0u, 1u}) {
        auto launch = fixture::config();
        launch.user_sgprs.resize(14);
        launch.user_sgprs[13] = high;
        execute(fixture::bfe_scc_exec(), fixture::Words(64, high ? 7 : 11), 0x5497b04200ull + high,
                launch);
    }
}

TEST(ArbitraryPlaceholderGpu, AnUnloadedHighWordKeepsTheSameExecSelection) {
    execute(fixture::bfe_scc_exec(true), fixture::Words(64, 11), 0x5497b04300ull);
}

TEST(ArbitraryPlaceholderGpu, AProvidedSccSelectsExecForEveryLane) {
    for (uint32_t input : {0u, 1u}) {
        auto launch = fixture::config();
        launch.user_sgprs[4] = input;
        execute(fixture::implicit_scc_exec(1), fixture::Words(64, input ? 11 : 7),
                0x5497b04400ull + input, launch);
    }
}

TEST(ArbitraryPlaceholderGpu, AnUnloadedSccRetainsItsComputedExecSelection) {
    execute(fixture::implicit_scc_exec(2), fixture::Words(64, 7), 0x5497b04500ull);
}

// s12 is a value that went through VCC, broadcast. Zero in its place would store 22 in every lane.
TEST(ArbitraryPlaceholderGpu, AValueThroughVccIsTheRightOneWhoeverAnswers) {
    using prosper::gpu::dispatcher::ValiditySource;
    uint64_t address = 0x5497b03700ull;
    for (const auto source : {ValiditySource::Plan, ValiditySource::Analysis}) {
        SCOPED_TRACE(static_cast<int>(source));
        prosper::gpu::dispatcher::ValiditySourceScope scope(source);
        execute(prosper::test::dispatch_validity::value_through_vcc(),
                prosper::test::dispatch_validity::expected(), address++);
        execute(prosper::test::dispatch_validity::table_address_formed_twice(),
                std::vector<uint32_t>(64, 78u), address++);
        EXPECT_GE(scope.regions, 1u);
    }
}

namespace {
// Behind the unloaded compare the marks refuse the first of these programs, and the analysis proves its
// reads. Zero in place of the word written before the first arm would leave 5 * (lane + 5) plus the
// inner loop's sum. `after`: added to the second arm's sum.
void execute_two_arms(const fixture::Words& code, uint32_t added, uint64_t address,
                      uint32_t after = 0) {
    namespace two_arms = prosper::test::two_arm_reads;
    for (const uint32_t seed : {0x811c9dc5u, 0x5bd1e995u}) {
        SCOPED_TRACE(seed);
        auto input = two_arms::input(seed);
        const auto original = input;
        fixture::Words output(64, 0xdeadbeefu);
        const auto resources = two_arms::resources(reinterpret_cast<uint64_t>(input.data()),
                                                   reinterpret_cast<uint64_t>(output.data()));
        auto expected = two_arms::expected(original, added);
        for (uint32_t lane = 20; lane < 40; ++lane) expected[lane] += after;
        execute_with(code, expected, output, resources, address, fixture::config());
        EXPECT_EQ(input, original);   // the atomic ORs in zero
    }
}
}   // namespace

TEST(ArbitraryPlaceholderGpu, LanesASecondArmTakesReadWhatWasWrittenBeforeTheFirst) {
    execute_two_arms(prosper::test::two_arm_reads::program(), 0, 0x5497b05000ull);
}

TEST(ArbitraryPlaceholderGpu, WhatTheyReadMayComeFromTheFirstActiveLane) {
    namespace two_arms = prosper::test::two_arm_reads;
    execute_two_arms(two_arms::first_lane_added(), 5, 0x5497b05100ull);
    execute_two_arms(two_arms::behind_unloaded_compare(two_arms::first_lane_added()), 5,
                     0x5497b05180ull);
}

TEST(ArbitraryPlaceholderGpu, TheyKeepTheirWordWhenALaneOfItsRegisterIsWritten) {
    namespace two_arms = prosper::test::two_arm_reads;
    execute_two_arms(two_arms::lane_write_in_arm(), 0, 0x5497b05200ull);
    execute_two_arms(two_arms::lane_write_in_loop(), 0, 0x5497b05300ull);
    // The dispatcher runs this one, where a lane write keeps the register's other lanes.
    execute_two_arms(two_arms::behind_unloaded_compare(two_arms::lane_write_in_arm()), 0,
                     0x5497b05280ull);
}

// The last pass adds the field the pass before it left in VCC_LO: the low four bits of 10.
TEST(ArbitraryPlaceholderGpu, TheyAddTheVccDwordTheirLoopCarries) {
    execute_two_arms(prosper::test::two_arm_reads::vcc_dword_carried(), 0, 0x5497b05400ull, 10);
}

// v0 = VCC ? 1 : 0 in a loop, s20 = its first active lane, and v1 counts the passes in which a lane has
// that value. Lane k makes 65 - k passes; in the first only lane 0 is in VCC.
TEST(ArbitraryPlaceholderGpu, ALaneMaskSelectReachesItsFirstLaneReadInTheDispatcher) {
    fixture::Words expected(64);
    for (uint32_t lane = 0; lane < 64; ++lane) expected[lane] = lane ? 64 - lane : 65;
    execute({0x7e040300u, 0x7e080300u, 0x7e020280u, 0xbeea0481u, 0xbe84047eu, 0x7e000281u,
             0x02000080u,   // v_cndmask v0, 0, v0
             0x7e280500u,   // v_readfirstlane s20, v0
             0x4a060281u, 0x7d840014u, 0x02020701u, 0x7e000210u, 0xd4c1006au, 0x00018104u,
             0x87fe6a7eu, 0xbf880002u, 0x4a080881u, 0xbf82fff3u, 0xbefe0404u, 0xe0702000u,
             0x80020102u, 0xbf810000u},
            expected, 0x5497b05500ull);
}

// v_lshrrev_b64, v_lshlrev_b64 and v_ashrrev_i64 of SGPR and VGPR pairs, VCC and inline constants. The
// store is (sum of the low words) + 3 * (xor of the high words, 24 bits).
TEST(ArbitraryPlaceholderGpu, SixtyFourBitShiftsTakeEveryKindOfPair) {
    constexpr uint64_t scalar = 0x0123456789abcdefull, vcc = 0xfeedbeef0badf00dull;
    fixture::Words expected(64);
    for (uint32_t lane = 0; lane < 64; ++lane) {
        const uint64_t values[] = {scalar >> lane,
                                   vcc >> lane,
                                   (~uint64_t{1}) >> lane,
                                   scalar << lane,
                                   static_cast<uint64_t>(static_cast<int64_t>(vcc) >> lane),
                                   uint64_t{7} << lane};
        uint32_t low = 0, high = 0;
        for (const uint64_t value : values) {
            low += static_cast<uint32_t>(value);
            high ^= static_cast<uint32_t>(value >> 32);
        }
        expected[lane] = low + 3u * (high & 0xffffffu);
    }
    execute({0xbe9403ffu, 0x89abcdefu, 0xbe9503ffu, 0x01234567u,   // s[20:21]
             0xbeea03ffu, 0x0badf00du, 0xbeeb03ffu, 0xfeedbeefu,   // vcc
             0xd7000002u, 0x00002900u,   // v_lshrrev_b64 v[2:3], v0, s[20:21]
             0xd7000004u, 0x0000d500u,   // v_lshrrev_b64 v[4:5], v0, vcc
             0xd7000006u, 0x00018500u,   // v_lshrrev_b64 v[6:7], v0, -2
             0x7e100214u, 0x7e120215u,   // v[8:9] = s[20:21]
             0xd6ff0008u, 0x00021100u,   // v_lshlrev_b64 v[8:9], v0, v[8:9]
             0xd701000au, 0x0000d500u,   // v_ashrrev_i64 v[10:11], v0, vcc
             0xd6ff000cu, 0x00010f00u,   // v_lshlrev_b64 v[12:13], v0, 7
             0x3a060b03u, 0x3a060f03u, 0x3a061303u, 0x3a061703u, 0x3a061b03u,
             0x16060683u, 0x4a040902u, 0x4a040d02u, 0x4a041102u, 0x4a041502u,
             0x4a041902u, 0x4a040702u, 0xe0702000u, 0x80020200u, 0xbf810000u},
            expected, 0x5497b05600ull);
}

// for (v4 = lane; v4 < 64; ++v4) { s[14:15] = v4 < 32; v1 += s14 + s[14:15].lane; }  out[lane] = v1
// The low word of a mask made inside a loop that lanes leave one after the other.
TEST(ArbitraryPlaceholderGpu, AMaskWordReadInsideALoopHasTheLanesStillInIt) {
    const fixture::Words code{
        0x7e040300u, 0x7e080300u, 0x7e020280u, 0xbe84047eu, 0xd4c1000eu, 0x00014104u,
        0xd5286a01u, 0x003a020eu, 0xd4c1006au, 0x00018104u, 0x87fe6a7eu, 0xbf880002u,
        0x4a080881u, 0xbf82fff6u, 0xbefe0404u, 0xe0702000u, 0x80020102u, 0xbf810000u,
    };
    fixture::Words expected(64, 0);
    uint64_t exec = ~0ull;
    for (uint32_t step = 0; exec; ++step) {
        uint64_t below = 0, stays = 0;
        for (uint32_t lane = 0; lane < 64; ++lane) {
            below |= uint64_t{lane + step < 32} << lane;
            stays |= uint64_t{lane + step < 64} << lane;
        }
        below &= exec;
        for (uint32_t lane = 0; lane < 64; ++lane)
            if (exec >> lane & 1u)
                expected[lane] += static_cast<uint32_t>(below) + (below >> lane & 1u);
        exec &= stays;
    }
    execute(code, expected, 0x5497b03c00ull);
}
