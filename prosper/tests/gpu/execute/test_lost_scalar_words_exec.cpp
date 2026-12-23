// A scalar word the guest wrote is never read as zero because a lowering kept only a lane mask of
// it: the device computes the guest's value, or the program is refused by name.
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

// VCC is a compare's mask (lanes 0..29); an arm that runs when s20 is not 10 writes 7 to it. Then
// v1 = lane + vcc_lo.
Words mask_or_words(uint32_t s20) {
    return program({0xbe940380u | s20,
                    0x7d88009eu,   // v_cmp_gt_u32 vcc, 30, v0
                    0xbf078a14u, 0xbf840002u,   // s_cmp_lg_u32 s20, 10; s_cbranch_scc0 +2
                    0xbeea0387u, 0xbeeb0380u,   // vcc = 7
                    0x4a02006au});
}

// The two writers of VCC in the two arms of one branch, each with its own v2, added to v1.
Words words_else_mask(uint32_t s20) {
    return program({0xbe940380u | s20, 0x7e040281u, 0xbf078a14u, 0xbf840003u, 0xbeea0387u,
                    0xbeeb0380u, 0xbf820002u, 0x7d88009eu, 0x7e040282u, 0x4a02006au, 0x4a020501u});
}
}   // namespace

TEST(LostScalarWords, ALoopCarriesTheFieldAnInstructionPutInVcc) {
    execute(vcc_field_carried(), lane_plus(10), 0x5586000100ull);
}

TEST(LostScalarWords, ALoopCarriesTheBitMaskAnInstructionPutInAPair) {
    execute(bit_mask_carried(), lane_plus(0x1ff8), 0x5586000200ull);
}

TEST(LostScalarWords, AMergeTakesTheWordOfAnEdgeThatHoldsALaneMask) {
    execute(mask_or_words(10), lane_plus(0x3fffffff), 0x5586000300ull);
    execute(mask_or_words(11), lane_plus(7), 0x5586000301ull);
    execute(words_else_mask(10), lane_plus(0x3fffffff + 2), 0x5586000302ull);
    execute(words_else_mask(11), lane_plus(7 + 1), 0x5586000303ull);
}

TEST(LostScalarWords, TheDispatcherCarriesTheFieldAnInstructionPutInVcc) {
    execute(dispatched(vcc_field_carried()), lane_plus(10), 0x5586000400ull);
}

TEST(LostScalarWords, AWave32LoopCarriesTheSameWords) {
    execute(vcc_field_carried(), lane_plus(10), 0x5586000500ull, 32);
    execute(bit_mask_carried(), lane_plus(0x1ff8), 0x5586000501ull, 32);
    execute(dispatched(vcc_field_carried()), lane_plus(10), 0x5586000502ull, 32);
}

// The compare's word is per wave: lanes 0..29 in the first, none in the second.
TEST(LostScalarWords, AWave32MergeTakesEachWavesOwnMask) {
    const auto masks = [](uint32_t added) {
        Words out = lane_plus(added);
        for (uint32_t lane = 0; lane < 32; ++lane) out[lane] += 0x3fffffff;
        return out;
    };
    for (const bool dispatcher : {false, true}) {
        const auto route = [&](const Words& code) { return dispatcher ? dispatched(code) : code; };
        const uint64_t address = dispatcher ? 0x5586000700ull : 0x5586000600ull;
        execute(route(mask_or_words(10)), masks(0), address, 32);
        execute(route(mask_or_words(11)), lane_plus(7), address + 1, 32);
        execute(route(words_else_mask(10)), masks(2), address + 2, 32);
        execute(route(words_else_mask(11)), lane_plus(7 + 1), address + 3, 32);
    }
}
