// A workgroup that is smaller than its wave: the lanes past it are not launched, so EXEC lacks them
// and no store of theirs lands. It runs in a host subgroup of the whole wave.
#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace fixture = prosper::test::arbitrary_placeholder;
namespace live = prosper::frontend;
using namespace prosper::gpu;

namespace {
constexpr uint32_t kUntouched = 0xdeadbeefu;

// Each lane stores how many lanes EXEC has, and the first of them 1000 more.
constexpr std::array<uint32_t, 13> kElection{
    0xbe8e107eu,   // s_bcnt1_i32_b64 s14, exec
    0x7e040280u,   // v2 = 0
    0xbeea147eu,   // s_ff1_i32_b64 vcc_lo, exec
    0x8fea6a81u,   // s_lshl_b64 vcc, 1, vcc_lo
    0xbeea246au,   // s_and_saveexec_b64 vcc, vcc
    0x7e0402ffu, 1000u,   // v2 = 1000
    0xbefe046au,   // s_mov_b64 exec, vcc
    0xbf8a0000u,   // s_barrier
    0x4a04040eu,   // v2 += s14
    0xe0702000u, 0x80020200u,   // buffer_store_dword v2, v0, s[8:11] idxen
    0xbf810000u,
};

// A reduction over the whole wave: the lanes that are not in EXEC are switched on and give zeros.
constexpr std::array<uint32_t, 22> kReduction{
    0xbe90047eu,   // s_mov_b64 s[16:17], exec
    0xbeea2810u,   // s_orn2_saveexec_b64 vcc, s[16:17]
    0x02040080u,   // v2 = vcc ? v0 : 0
    0x7e060287u,   // v3 = 7
    0xbefe046au,   // s_mov_b64 exec, vcc
    0xd7600012u, 0x00013f02u,   // v_readlane_b32 s18, v2, 31
    0xd7600013u, 0x00017f02u,   // v_readlane_b32 s19, v2, 63
    0xd7600014u, 0x00017f03u,   // v_readlane_b32 s20, v3, 63
    0x81121312u,   // s18 += s19
    0x81121412u,   // s18 += s20
    0x80ea1080u,   // s_sub_u32 vcc_lo, 0, s16
    0x82eb1180u,   // s_subb_u32 vcc_hi, 0, s17
    0x7e040212u,   // v2 = s18
    0xbeea246au,   // s_and_saveexec_b64 vcc, vcc: its lowest lane
    0x4a0404ffu, 1000u,   // v2 += 1000
    0xbefe046au,   // s_mov_b64 exec, vcc
    0xe0702000u, 0x80020200u,   // buffer_store_dword v2, v0, s[8:11] idxen
};

ComputeShaderConfig group_of(uint32_t threads, uint32_t local) {
    ComputeShaderConfig config = fixture::config();
    config.local_x = local;
    config.threads_x = threads;
    config.exact_thread_extent = threads % local != 0;
    return config;
}

std::vector<uint32_t> run(const ComputeShaderConfig& config, uint64_t address,
                          std::span<const uint32_t> code = kElection) {
    std::vector<uint32_t> output(64, kUntouched);
    const auto resources = fixture::table(reinterpret_cast<uint64_t>(output.data()));
    ComputeItem item;
    item.code_addr = address;
    item.spirv = recompile_compute(code.data(), code.size(), &resources, config,
                                   {RecompileDiagnosticStage::Compute, address});
    EXPECT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(address);
    if (item.spirv.empty()) return {};
    item.required_subgroup_size = 64;
    item.resources = std::make_shared<ShaderResourceTable>(resources);
    item.user_sgprs = config.user_sgprs;
    item.recompile_config_available = true;
    item.recompile_config = config;
    item.launch.local_x = config.local_x;
    item.launch.threads_x = config.threads_x;
    item.launch.local_y = item.launch.local_z = item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    EXPECT_TRUE(live::execute_live_compute_items({item}));
    return output;
}
}   // namespace

TEST(PartWave, OnlyTheLaunchedLanesCountAndStore) {
    ASSERT_TRUE(prosper::test::render_vk_ctx().ok);
    const auto shared = shared_vulkan_context();
    ASSERT_TRUE(shared.valid());
    if (select_native_compute_subgroup_size(shared, group_of(32, 32), true, false, true) != 64)
        GTEST_SKIP() << "enabled exact subgroup contract unavailable";
    live::execute_live_compute_items({});
    ASSERT_TRUE(live::live_compute_storage_image_device().adopted);
    struct Launch {
        uint32_t threads, local;
    };
    uint64_t address = 0x57960000ull;
    for (const Launch launch : {Launch{32, 32}, Launch{1, 1}, Launch{48, 48}, Launch{20, 32}}) {
        SCOPED_TRACE(testing::Message() << launch.threads << " threads in " << launch.local);
        std::vector<uint32_t> want(64, kUntouched);
        for (uint32_t lane = 0; lane < launch.threads; ++lane)
            want[lane] = launch.threads + (lane ? 0u : 1000u);
        EXPECT_EQ(run(group_of(launch.threads, launch.local), address), want);
        address += 0x100;
    }
}

// A NOT also sets the bits of the lanes that were not launched, which a count of the word includes
// and a ballot does not.
TEST(PartWave, ACountOfAnInvertedMaskIsRefused) {
    const auto accepted = [](uint32_t local, bool inverted, uint32_t then = 0xbf800000u,
                             uint32_t first = 0u) {
        const std::vector<uint32_t> code{0x7d8a0085u,   // v_cmp_ne_u32 vcc, 5, v0
                                         first ? first
                                         : inverted
                                             ? 0xbe80086au
                                             : 0xbe80046au,   // s_not_b64 / s_mov_b64 s[0:1], vcc
                                         then,
                                         0xbe8e1000u,   // s_bcnt1_i32_b64 s14, s[0:1]
                                         0x7e04020eu,   // v2 = s14
                                         0xe0702000u,
                                         0x80020200u,
                                         0xbf810000u};
        std::vector<uint32_t> output(64);
        const auto resources = fixture::table(reinterpret_cast<uint64_t>(output.data()));
        ComputeShaderConfig config = group_of(local, local);
        config.native_subgroup_size = 64;
        return !recompile_compute(code.data(), code.size(), &resources, config).empty();
    };
    EXPECT_TRUE(accepted(32, false));
    EXPECT_FALSE(accepted(32, true));
    EXPECT_TRUE(accepted(32, true, 0x87807e00u)) << "s_and_b64 s[0:1], s[0:1], exec";
    EXPECT_FALSE(accepted(32, true, 0x87826a00u)) << "s_and_b64 s[2:3], s[0:1], vcc";
    EXPECT_FALSE(accepted(32, true, 0x87807e00u, 0xbe80286au))
        << "s_orn2_saveexec_b64 s[0:1], vcc leaves the absent lanes in EXEC";
    EXPECT_TRUE(accepted(64, true)) << "a whole wave launches every lane";
}

// Such a program makes lanes work that were never launched, and its masks as numbers have their bits. Only
// it gets a module in which they run (SpirvCompute::absent_lanes_run).
TEST(PartWave, LanesThatWereNotLaunchedWorkWhenTheProgramSetsTheirExec) {
    ASSERT_TRUE(prosper::test::render_vk_ctx().ok);
    const auto shared = shared_vulkan_context();
    ASSERT_TRUE(shared.valid());
    if (select_native_compute_subgroup_size(shared, group_of(32, 32), true, false, true) != 64)
        GTEST_SKIP() << "enabled exact subgroup contract unavailable";
    live::execute_live_compute_items({});
    std::vector<uint32_t> reduction(kReduction.begin(), kReduction.end());
    reduction.push_back(0xbf810000u);
    // v2 = the bits of s_not_b64 of (lane != 5)
    const std::vector<uint32_t> inverted_count{0x7d8a0085u, 0xbe80086au, 0xbe8e1000u, 0x7e04020eu,
                                               0xe0702000u, 0x80020200u, 0xbf810000u};
    uint64_t address = 0x57970000ull;
    for (const uint32_t threads : {32u, 20u}) {
        SCOPED_TRACE(testing::Message() << threads << " threads");
        ComputeShaderConfig config = group_of(threads, 32);
        config.mask_words_retry = true;   // as the live backend asks for
        std::vector<uint32_t> want(64, kUntouched);
        // Lane 31 gives its number, or a zero when it is absent; lane 63 a zero, and 7 for having run.
        for (uint32_t lane = 0; lane < threads; ++lane)
            want[lane] = (threads == 32 ? 31u : 0u) + 7u + (lane ? 0u : 1000u);
        EXPECT_EQ(run(config, address, reduction), want);
        std::fill_n(want.begin(), threads, 64u - threads + 1u);
        EXPECT_EQ(run(config, address + 0x100, inverted_count), want);
        address += 0x200;
    }
}

TEST(PartWave, IsOnlyChosenWhenAskedFor) {
    ASSERT_TRUE(prosper::test::render_vk_ctx().ok);
    const auto shared = shared_vulkan_context();
    const auto chosen = [&](uint32_t local, bool part_wave) {
        return select_native_compute_subgroup_size(shared, group_of(local, local), true, false,
                                                   part_wave);
    };
    if (chosen(64, false) != 64) GTEST_SKIP() << "enabled exact subgroup contract unavailable";
    EXPECT_EQ(chosen(32, false), 0u);
    EXPECT_EQ(chosen(32, true), 64u);
    EXPECT_EQ(chosen(96, true), 0u) << "a whole wave and a part of one";
}
