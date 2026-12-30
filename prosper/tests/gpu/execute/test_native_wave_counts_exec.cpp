// A host subgroup of the guest wave's size counts lanes by itself in every region: MBCNT over a mask
// and the LDS counters of APPEND and CONSUME. Runs the module through the live compute backend.
#include "fixtures/compute_quad_or.hpp"
#include "fixtures/render_runner.h"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {
namespace fixture = prosper::test::compute_quad_or;
namespace live = prosper::frontend;
using namespace prosper::gpu;
constexpr uint32_t kLanes = 64;

// lds[8] = 5; if (lane & 3) out[lane] = mbcnt(exec) | append(lds[8]) << 8 | consume(lds[8]) << 16.
// The branch around it is a scalar one. The reduction over quads beside a barrier keeps the program
// out of the dispatcher, which counts in its own way.
std::vector<uint32_t> program() {
    std::vector<uint32_t> code{
        0x7e080280u,   // v_mov_b32 v4, 0
        0x36020083u,   // v_and_b32 v1, 3, v0
        0xbefc0380u,   // s_mov_b32 m0, 0
        0x7e0a0285u,   // v_mov_b32 v5, 5
        0xd8340008u, 0x00000504u,   // ds_write_b32 v4, v5 offset:8
        0xbf8a0000u,   // s_barrier
        0x380e02fau, 0xff08b101u,   // v_or_b32_dpp v7, v1, v1 quad_perm:[1,0,3,2]
        0x7d8a0280u,   // v_cmp_ne_u32 vcc, 0, v1
        0xbe86246au,   // s_and_saveexec_b64 s[6:7], vcc
        0x7e0a0505u,   // v_readfirstlane_b32 s5, v5: a known number would remove the branch
        0xbf078005u,   // s_cmp_lg_u32 s5, 0
        0xbf840000u,   // s_cbranch_scc0: the target is set below
    };
    const size_t skip = code.size() - 1;
    code.insert(code.end(), {
                                0xd7650002u,
                                0x0001007eu,   // v_mbcnt_lo_u32_b32 v2, exec_lo, 0
                                0xd7660002u,
                                0x0002047fu,   // v_mbcnt_hi_u32_b32 v2, exec_hi, v2
                                0xd8f80008u,
                                0x03000000u,   // ds_append v3 offset:8
                                0xbf8c0000u,   // s_waitcnt 0
                                0xd8f40008u,
                                0x06000000u,   // ds_consume v6 offset:8
                                0xbf8c0000u,   // s_waitcnt 0
                                0xd76f0002u,
                                0x04091103u,   // v_lshl_or_b32 v2, v3, 8, v2
                                0xd76f0002u,
                                0x04092106u,   // v_lshl_or_b32 v2, v6, 16, v2
                                0xe0702000u,
                                0x80020200u,   // buffer_store_dword v2, v0, s[8:11], 0 idxen
                            });
    code[skip] |= static_cast<uint32_t>(code.size() - skip - 1);
    code.insert(code.end(), {0xbefe0406u, 0xbf810000u});   // s_mov_b64 exec, s[6:7]; s_endpgm
    return code;
}

}   // namespace

TEST(NativeWaveCounts, CountTheLanesOfTheMask) {
    ASSERT_TRUE(prosper::test::render_vk_ctx().ok);
    ComputeItem item;
    item.recompile_config = fixture::config(64, kLanes, 64);
    if (select_native_compute_subgroup_size(shared_vulkan_context(), item.recompile_config, true,
                                            false) != 64)
        GTEST_SKIP() << "no host subgroup of 64 lanes";
    std::vector<uint32_t> out(kLanes, fixture::sentinel);
    auto resources = fixture::table(kLanes);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the guest address of the output.
    resources.resources.front().gpu_addr = reinterpret_cast<uint64_t>(out.data());
    item.code_addr = fixture::address();
    item.spirv = fixture::compile(program(), resources, item.recompile_config, item.code_addr);
    ASSERT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(item.code_addr);
    item.required_subgroup_size = 64;
    item.resources = std::make_shared<ShaderResourceTable>(resources);
    item.user_sgprs = item.recompile_config.user_sgprs;
    item.recompile_config_available = true;
    item.launch.local_x = item.launch.threads_x = kLanes;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    ASSERT_TRUE(live::execute_live_compute_items({item}));
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        const uint32_t before = lane / 4 * 3 + lane % 4 - 1;
        const uint32_t expected =
            lane % 4 ? before | 5u << 8u | (5u + 48u) << 16u : fixture::sentinel;
        EXPECT_EQ(out[lane], expected) << "lane " << lane;
    }
}
