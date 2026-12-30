// A real exact64 dispatch must preserve the initialized low half and arbitrary old high half.
#include <cstdint>
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/dispatch_validity.hpp"
#include "fixtures/inactive_compute_word.hpp"
#include "fixtures/render_runner.h"
#include "fixtures/two_arm_reads.hpp"
#include "shared/live/live_compute.hpp"
#include <gtest/gtest.h>
#include <algorithm>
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
    if (select_native_compute_subgroup_size(shared, launch, true, false) != launch.wave_size)
        GTEST_SKIP() << "enabled exact subgroup contract unavailable";
    live::execute_live_compute_items({});
    const auto device = live::live_compute_storage_image_device();
    ASSERT_TRUE(device.initialized);
    ASSERT_TRUE(device.adopted);
    ComputeItem item;
    item.code_addr = address;
    item.spirv = recompile_compute(code.data(), code.size(), &resources, launch,
                                   {RecompileDiagnosticStage::Compute, item.code_addr});
    ASSERT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(item.code_addr);
    item.required_subgroup_size = launch.wave_size;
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

// A ray tracer keeps the masks of the branches it has yet to take in two registers, one lane per level:
//   s_add_i32 s50, s0, 5
//   v_mov_b32_e32 v21, v0   (v20 has no value at all)
//   v_cmp_gt_u32_e32 vcc, 40, v0
//   s_and_saveexec_b64 s[6:7], vcc
//   v_writelane_b32 v20, exec_lo, s50
//   v_writelane_b32 v21, exec_hi, s50
//   s_mov_b64 exec, s[6:7]
//   s_cmp_lg_u32 s50, 0
//   s_cbranch_scc0 10   (never)
//   v_cmpx_lt_u32_e32 7, v0
//   s_mov_b64 s[56:57], exec
//   v_readlane_b32 vcc_lo, v20, s50
//   v_readlane_b32 vcc_hi, v21, s50
//   s_and_b64 vcc, s[56:57], vcc
//   s_mov_b64 exec, s[6:7]
//   v_cndmask_b32_e64 v1, 22, 11, vcc
//   buffer_store_dword v1, v0, s[8:11], 0 idxen
TEST(ArbitraryPlaceholderGpu, AStackOfMasksInTheLanesOfARegister) {
    const fixture::Words code = {0x81328500u, 0x7e2a0300u, 0x7d8800a8u, 0xbe86246au, 0xd7610014u,
                                 0x0000647eu, 0xd7610015u, 0x0000647fu, 0xbefe0406u, 0xbf078032u,
                                 0xbf84000au, 0x7da20087u, 0xbeb8047eu, 0xd760006au, 0x00006514u,
                                 0xd760006bu, 0x00006515u, 0x87ea6a38u, 0xbefe0406u, 0xd5010001u,
                                 0x01a91696u, 0xe0702000u, 0x80020100u, 0xbf810000u};
    auto launch = fixture::config();
    launch.only_mask_words_by_ballot = true;
    fixture::Words expected(64, 22);
    std::fill(expected.begin() + 8, expected.begin() + 40, 11);
    execute(code, expected, 0x5497b02400ull, launch);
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
TEST(ArbitraryPlaceholderGpu, AValueThroughVccIsTheRightOne) {
    execute(prosper::test::dispatch_validity::value_through_vcc(),
            prosper::test::dispatch_validity::expected(), 0x5497b03700ull);
    execute(prosper::test::dispatch_validity::table_address_formed_twice(),
            std::vector<uint32_t>(64, 78u), 0x5497b03701ull);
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

// s20 = v5 of lane 1, a register the lanes from 48 on never loaded, and s[4:7] = the V# in record s20
// of a table. The load through it is a block further on, in a program that only the dispatcher takes.
TEST(ArbitraryPlaceholderGpu, ALoadFromAChosenBufferFollowsTheChoiceIntoALaterBlock) {
    alignas(16) static uint32_t payload[2][64];
    alignas(16) static uint32_t records[2][30];   // the V# is at +8 of a 120-byte record
    const auto describe = [](uint32_t* words, const void* data, uint32_t stride, uint32_t count) {
        const auto address = reinterpret_cast<uint64_t>(data);
        words[0] = static_cast<uint32_t>(address);
        words[1] = static_cast<uint32_t>(address >> 32) | stride << 16;
        words[2] = count;
        words[3] = 0xfacu | (20u << 12u);
    };
    fixture::Words expected(64, 5), output(64, 0xdeadbeefu);
    for (uint32_t record = 0; record < 2; ++record) {
        for (uint32_t lane = 0; lane < 64; ++lane) payload[record][lane] = 100 * record + lane + 1;
        describe(&records[record][2], payload[record], 4, 64);
    }
    for (uint32_t lane = 0; lane < 32; ++lane) expected[lane] = payload[1][lane];
    const fixture::Words code{
        // Three blocks no structured form takes.
        0x7e020296u, 0x7c020300u, 0xbf860001u, 0x7e040281u, 0x7d840300u,
        0xbf870001u, 0xbf82fffdu, 0x7d8800b0u, 0xbe8c246au,   // the lanes below 48:
        0x360a0081u, 0xbefe040cu,   //   v5 = lane & 1
        0x7e020280u, 0xd7600014u, 0x00010305u,   // v1 = 0; s20 = v5[1]
        0x936aff14u, 0x00000078u,   // vcc_lo = 120 * s20
        0xf4280100u, 0xd4000008u,   // s[4:7] = s_buffer_load_dwordx4 s[0:3], vcc_lo + 8
        0x7d8800a0u, 0xbe8e246au, 0xbf880002u,   // the lanes below 32:
        0xe0302000u, 0x80010100u,   //   v1 = buffer_load_dword v0, s[4:7] idxen
        0xbefe040eu, 0x7d8a0280u, 0x02020285u,   // v1 = v1 ? v1 : 5
        0xe0702000u, 0x80020100u, 0xbf810000u,
    };
    auto launch = fixture::config();
    describe(launch.user_sgprs.data(), records, 120, 2);
    describe(launch.user_sgprs.data() + 8, output.data(), 4, 64);
    ShaderResourceTable resources;
    add_compute_buffer_resources(resources, code.data(), code.size(), launch.user_sgprs.data(),
                                 launch.user_sgprs.size());
    assign_convention_bindings(resources, 2);
    ASSERT_TRUE(resources.by_fetch_pc(21) && resources.by_fetch_pc(21)->table_entries.size() == 2);
    execute_with(code, expected, output, resources, 0x5497b05700ull, launch);
}

// A ray traversal keeps its stack in the lanes of a register it never loads as a whole, and branches
// on what it reads back. Lane 1 of v5 was loaded, lane 60 was not: its word equals itself all the same.
TEST(ArbitraryPlaceholderGpu, TheDispatcherBranchesOnALaneOfAPartlyLoadedRegister) {
    execute({0x7e020296u, 0x7c020300u, 0xbf860001u, 0x7e040281u, 0x7d840300u, 0xbf870001u,
             0xbf82fffdu,   // only the dispatcher takes this
             0x7d8800b0u, 0xbe8c246au, 0x360a0081u, 0xbefe040cu,   // v5 = lane & 1 below 48
             0x7e020280u, 0xd7600014u, 0x00010305u,   // s20 = v5[1]
             0xbf068114u, 0xbf840001u, 0x7e020287u,   // if (s20 == 1) v1 = 7
             0xd7600014u, 0x00017905u,   // s20 = v5[60]
             0xbf061414u, 0xbf850001u, 0x7e020289u,   // if (s20 != s20) v1 = 9
             0xe0702000u, 0x80020100u, 0xbf810000u},
            fixture::Words(64, 7), 0x5497b05800ull);
}

// v22[0] = the low half of s_bfm_b64 s[16:17], 12, 4, read back in the next block.
TEST(ArbitraryPlaceholderGpu, AWave32BitfieldPairComesBackFromItsSlot) {
    ComputeShaderConfig launch;
    launch.mask_words_retry = false;
    launch.local_x = 64;
    launch.wave_size = launch.native_subgroup_size = 32;
    launch.user_sgprs.resize(12);
    prosper::test::complete_compute_launch(launch);
    execute({0x7e020296u, 0x7c020300u, 0xbf860001u, 0x7e040281u, 0x7d840300u, 0xbf870001u,
             0xbf82fffdu,   // only the dispatcher takes this
             0x9290848cu, 0xd7610016u, 0x00010010u,   // v22[0] = s16
             0xbf820000u, 0xd7600001u, 0x00010116u, 0x7e020201u,   // v1 = v22[0]
             0xe0702000u, 0x80020100u, 0xbf810000u},
            fixture::Words(64, 0xfff0), 0x5497b05a00ull, launch);
}

// v22[0] holds the number 5, then the lanes that were on before a branch. Those, read back two blocks
// later, are ANDed with the lanes above 8.
TEST(ArbitraryPlaceholderGpu, AWave32SlotGivesBackTheMaskThatFollowedANumber) {
    ComputeShaderConfig launch;
    launch.mask_words_retry = false;
    launch.local_x = 64;
    launch.wave_size = launch.native_subgroup_size = 32;
    launch.user_sgprs.resize(12);
    prosper::test::complete_compute_launch(launch);
    fixture::Words expected(64, 0);
    for (uint32_t lane = 0; lane < 64; lane += 2) expected[lane] = lane > 8 ? 7 : 3;
    execute({0x7e020296u, 0x7c020300u, 0xbf860001u, 0x7e040281u, 0x7d840300u, 0xbf870001u,
             0xbf82fffdu,   // only the dispatcher takes this
             0xbe900385u, 0xd7610016u, 0x00010010u,   // v22[0] = 5
             0x7e020280u, 0x7e060287u, 0x36040081u, 0x7d840480u, 0xbe8c3c6au,   // the even lanes:
             0x7d8800a8u, 0xbe803c6au,   //   those below 40:
             0xd7610016u, 0x00010000u,   //     v22[0] = the even lanes
             0xbf880001u, 0x7e020283u, 0xbefe030cu,   //     v1 = 3
             0x7d820088u, 0xd7600001u, 0x00010116u, 0x876a6a01u,   // vcc = v22[0] & (lane > 8)
             0xbf860001u, 0x02020701u,   // if (vcc) v1 = vcc ? 7 : v1
             0xe0702000u, 0x80020100u, 0xbf810000u},
            expected, 0x5497b05900ull, launch);
}
