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
    const auto module = recompile_compute(words.data(), words.size(), &resources, launch,
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_TRUE(module.empty());
    if (module.empty()) {
        EXPECT_NE(last_terminal_reject_reason(address).find("origin=lost-definition word=v6"),
                  std::string::npos);
    } else {
        auto expected = fixture::Words(64, 7);
        expected[0] = 13;
        execute(words, expected, address, launch);
    }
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
    const auto module = recompile_compute(words.data(), words.size(), &resources, launch,
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_TRUE(module.empty());
    if (module.empty()) {
        EXPECT_NE(last_terminal_reject_reason(address).find("origin=lost-definition word=v6"),
                  std::string::npos);
    } else {
        // An unsafe guard-removal mutation must be detected by an actual exact64 dispatch.
        fixture::Words expected(64, 7);
        expected[0] = 13;
        execute(words, expected, address, launch);
    }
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
    const auto module = recompile_compute(words.data(), words.size(), &resources, launch,
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_TRUE(module.empty());
    if (module.empty()) {
        EXPECT_NE(last_terminal_reject_reason(address).find("origin=lost-definition word=v6"),
                  std::string::npos);
    } else {
        execute(words, fixture::partial_old_expected(), address, launch);
    }
}

TEST(ArbitraryPlaceholderGpu, AnAliasedBankDestinationCannotInventItsLostSource) {
    const auto words = fixture::relative_after_writelane(true, true, true);
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.user_sgprs[0] = 13;
    launch.user_sgprs[4] = 1;
    constexpr uint64_t address = 0x5497b03700ull;
    const auto module = recompile_compute(words.data(), words.size(), &resources, launch,
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_TRUE(module.empty());
    if (module.empty()) {
        EXPECT_NE(last_terminal_reject_reason(address).find("origin=lost-definition word=v6"),
                  std::string::npos);
    } else {
        auto expected = fixture::Words(64, 7);
        expected[0] = 13;
        execute(words, expected, address, launch);
    }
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
        EXPECT_GE(scope.regions, 1u);
    }
}

namespace {
// The marks refuse these programs, the validity analysis proves their reads. Zero in place of the word
// written before the first arm would leave 5 * (lane + 5) plus the inner loop's sum.
void execute_two_arms(const fixture::Words& code, uint32_t added, uint64_t address) {
    namespace two_arms = prosper::test::two_arm_reads;
    for (const uint32_t seed : {0x811c9dc5u, 0x5bd1e995u}) {
        SCOPED_TRACE(seed);
        auto input = two_arms::input(seed);
        const auto original = input;
        fixture::Words output(64, 0xdeadbeefu);
        const auto resources = two_arms::resources(reinterpret_cast<uint64_t>(input.data()),
                                                   reinterpret_cast<uint64_t>(output.data()));
        execute_with(code, two_arms::expected(original, added), output, resources, address,
                     fixture::config());
        EXPECT_EQ(input, original);   // the atomic ORs in zero
    }
}
}   // namespace

TEST(ArbitraryPlaceholderGpu, LanesASecondArmTakesReadWhatWasWrittenBeforeTheFirst) {
    execute_two_arms(prosper::test::two_arm_reads::program(), 0, 0x5497b05000ull);
}

TEST(ArbitraryPlaceholderGpu, WhatTheyReadMayComeFromAWordTheLoopCarries) {
    namespace two_arms = prosper::test::two_arm_reads;
    execute_two_arms(two_arms::vcc_dword_carried(), 10, 0x5497b05200ull);
    execute_two_arms(two_arms::bit_mask_carried(), 0x1ff8, 0x5497b05300ull);
}

TEST(ArbitraryPlaceholderGpu, WhatTheyReadMayComeFromTheFirstActiveLane) {
    execute_two_arms(prosper::test::two_arm_reads::first_lane_added(), 5, 0x5497b05100ull);
}
