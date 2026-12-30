// A workgroup of 32 threads is half a Wave64: Onimusha's 0x227b56c100 counts a compare mask in one.
// Lanes that were never launched have no bit in the mask, so the counts are those of the launched.
#include "fixtures/compute_quad_or.hpp"
#include "fixtures/render_runner.h"
#include "shared/live/live_compute.hpp"
#include <gtest/gtest.h>
#include <memory>

namespace fixture = prosper::test::compute_quad_or;
namespace live = prosper::frontend;
using namespace prosper::gpu;

namespace {

constexpr uint32_t kCounts[] = {
    0xd4c40006u, 0x00020094u,   // v_cmp_gt_u32 s[6:7], 20, v0
    0xd4c1000cu, 0x00020094u,   // v_cmp_lt_u32 s[12:13], 20, v0
    0xbe841006u,   // s_bcnt1_i32_b64 s4, s[6:7]
    0xbe85100cu,   // s_bcnt1_i32_b64 s5, s[12:13]
    0xbe8e140cu,   // s_ff1_i32_b64 s14, s[12:13]
    0x8f058805u,   // s_lshl_b32 s5, s5, 8
    0x8f0e900eu,   // s_lshl_b32 s14, s14, 16
    0x88040504u,   // s_or_b32 s4, s4, s5
    0x88040e04u,   // s_or_b32 s4, s4, s14
    0x7e060204u,   // v_mov_b32 v3, s4
    0xe0702000u, 0x80020300u,   // store v3 at v0
    0xbf810000u,
};

std::vector<uint32_t> run(uint32_t local, std::span<const uint32_t> code) {
    std::vector<uint32_t> out(fixture::lanes, fixture::sentinel);
    auto resources = fixture::table();
    resources.resources.front().gpu_addr = reinterpret_cast<uint64_t>(out.data());
    ComputeItem item;
    item.code_addr = fixture::address();
    item.recompile_config = fixture::config(0, local);
    item.spirv = fixture::compile({code.begin(), code.end()}, resources, item.recompile_config,
                                  item.code_addr);
    EXPECT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(item.code_addr);
    if (item.spirv.empty()) return {};
    item.required_subgroup_size = compute_spirv_min_subgroup_size(item.spirv);
    item.resources = std::make_shared<ShaderResourceTable>(resources);
    item.user_sgprs = item.recompile_config.user_sgprs;
    item.recompile_config_available = true;
    item.launch.local_x = item.launch.threads_x = local;
    item.launch.local_y = item.launch.local_z = item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    EXPECT_TRUE(live::execute_live_compute_items({item}));
    return out;
}

constexpr uint32_t packed(uint32_t below, uint32_t above, uint32_t first_above) {
    return below | (above << 8u) | (first_above << 16u);
}

}   // namespace

TEST(PartialWaveMaskCounts, HalfAWave) {
    ASSERT_TRUE(prosper::test::render_vk_ctx().ok);
    const auto out = run(32, kCounts);
    ASSERT_EQ(out.size(), fixture::lanes);
    for (uint32_t lane = 0; lane < 32; ++lane) EXPECT_EQ(out[lane], packed(20, 11, 21)) << lane;
    EXPECT_EQ(out[32], fixture::sentinel);
}

TEST(PartialWaveMaskCounts, AWholeWaveAndAHalfOne) {
    ASSERT_TRUE(prosper::test::render_vk_ctx().ok);
    const auto out = run(96, kCounts);
    ASSERT_EQ(out.size(), fixture::lanes);
    for (uint32_t lane = 0; lane < 96; ++lane)
        EXPECT_EQ(out[lane], lane < 64 ? packed(20, 43, 21) : packed(0, 32, 0)) << lane;
}

// On the console these masks hold bits of lanes that no invocation stands for.
TEST(PartialWaveMaskCounts, AMaskThatNamesAbsentLanesIsRefused) {
    const auto compiles = [](uint32_t local, uint32_t writer) {
        const std::vector<uint32_t> code = {
            0xd4c40006u, 0x00020094u, writer,      0xbe84100cu,
            0x7e060204u, 0xe0702000u, 0x80020300u, 0xbf810000u,
        };
        return !fixture::compile(code, fixture::table(), fixture::config(0, local),
                                 fixture::address())
                    .empty();
    };
    constexpr uint32_t kNot = 0xbe8c0806u;   // s_not_b64 s[12:13], s[6:7]
    constexpr uint32_t kOrAll = 0x888cc106u;   // s_or_b64 s[12:13], s[6:7], -1
    constexpr uint32_t kAndAll = 0x878cc106u;   // s_and_b64 s[12:13], s[6:7], -1
    EXPECT_TRUE(compiles(64, kNot));
    EXPECT_FALSE(compiles(32, kNot));
    EXPECT_FALSE(compiles(32, kOrAll));
    EXPECT_TRUE(compiles(32, kAndAll));
}
