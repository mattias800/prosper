// A scalar word the guest wrote is never read as zero because a lowering kept only a lane mask of
// it: the device computes the guest's value.
#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fixture = prosper::test::arbitrary_placeholder;
namespace live = prosper::frontend;
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

namespace {
// Every program ends by storing v1 of each lane.
Words program(Words body) {
    body.insert(body.end(), {0xe0702000u, 0x80020100u, 0xbf810000u});
    return body;
}

// The lane number plus `added`, in all 64 lanes.
Words lane_plus(uint32_t added) {
    Words out(64);
    for (uint32_t lane = 0; lane < 64; ++lane) out[lane] = lane + added;
    return out;
}

void execute(const Words& code, const Words& expected, uint64_t address, uint32_t wave = 64) {
    auto launch = fixture::config();
    launch.wave_size = launch.native_subgroup_size = wave;
    ASSERT_TRUE(prosper::test::render_vk_ctx().ok);
    const auto shared = shared_vulkan_context();
    ASSERT_TRUE(shared.valid());
    if (select_native_compute_subgroup_size(shared, launch, wave < 64, false) != wave)
        GTEST_SKIP() << "enabled exact subgroup contract unavailable";
    live::execute_live_compute_items({});
    ASSERT_TRUE(live::live_compute_storage_image_device().adopted);
    Words output(64, 0xdeadbeefu);
    const auto resources = fixture::table(reinterpret_cast<uint64_t>(output.data()));
    ComputeItem item;
    item.code_addr = address;
    item.spirv = recompile_compute(code.data(), code.size(), &resources, launch,
                                   {RecompileDiagnosticStage::Compute, address});
    ASSERT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(address);
    item.required_subgroup_size = wave;
    item.resources = std::make_shared<ShaderResourceTable>(resources);
    item.user_sgprs = launch.user_sgprs;
    item.recompile_config_available = true;
    item.recompile_config = launch;
    item.launch.local_x = item.launch.threads_x = 64;
    item.launch.local_y = item.launch.local_z = item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    ASSERT_TRUE(live::execute_live_compute_items({item}));
    EXPECT_EQ(output, expected);
}

// The same program behind a loop with two ways out, which only the CFG dispatcher can emit.
Words dispatched(const Words& code) {
    Words out{0x7e040280u, 0x7c020100u, 0xbf860001u, 0x7e040281u,
              0x7d840100u, 0xbf870001u, 0xbf82fffdu};
    out.insert(out.end(), code.begin(), code.end());
    return out;
}

// v1 = lane + vcc_lo, twice; between the two, s_bfe_u64 vcc, s[20:21], {0, 4} with s20 = 10.
Words vcc_field_carried() {
    return program({0xbe94038au, 0xbe950380u, 0xbeea0383u, 0xbe9a0380u,
                    0x4a02006au,   // pc 4: v_add_nc_u32 v1, vcc_lo, v0
                    0x94eaff14u, 0x00040000u,   // s_bfe_u64 vcc, s[20:21], 0x40000
                    0x81148114u, 0x811a811au, 0xbf04821au, 0xbf85fff9u});
}

// The same loop around s_bfm_b64 s[22:23], s20, 3.
Words bit_mask_carried() {
    return program({0xbe94038au, 0xbe960383u, 0xbe9a0380u,
                    0x4a020016u,   // pc 3: v_add_nc_u32 v1, s22, v0
                    0x92968314u,   // s_bfm_b64 s[22:23], s20, 3
                    0x81148114u, 0x811a811au, 0xbf04821au, 0xbf85fffau});
}

}   // namespace

TEST(LostScalarWords, ALoopCarriesTheFieldAnInstructionPutInVcc) {
    execute(vcc_field_carried(), lane_plus(10), 0x5586000100ull);
}

TEST(LostScalarWords, ALoopCarriesTheBitMaskAnInstructionPutInAPair) {
    execute(bit_mask_carried(), lane_plus(0x1ff8), 0x5586000200ull);
}

TEST(LostScalarWords, TheDispatcherCarriesTheFieldAnInstructionPutInVcc) {
    execute(dispatched(vcc_field_carried()), lane_plus(10), 0x5586000400ull);
}

TEST(LostScalarWords, AWave32LoopCarriesTheSameWords) {
    execute(vcc_field_carried(), lane_plus(10), 0x5586000500ull, 32);
    execute(bit_mask_carried(), lane_plus(0x1ff8), 0x5586000501ull, 32);
    execute(dispatched(vcc_field_carried()), lane_plus(10), 0x5586000502ull, 32);
}
