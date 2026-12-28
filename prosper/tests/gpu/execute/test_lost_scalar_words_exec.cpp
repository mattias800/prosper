// A scalar word the guest wrote is never read as zero because a lowering kept only a lane mask of
// it: the device computes the guest's value, or the program is refused by name.
#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/lost_scalar_words.hpp"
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
using namespace prosper::test::lost_scalar_words;

namespace {
// The lane number plus `added`, in all 64 lanes.
Words lane_plus(uint32_t added) {
    Words out(64);
    for (uint32_t lane = 0; lane < 64; ++lane) out[lane] = lane + added;
    return out;
}

// A block's phis come before anything else in it. Drivers take a module that breaks this rule.
bool phis_come_first(const Words& spirv) {
    bool others = false;
    for (size_t at = 5; at < spirv.size() && spirv[at] >> 16; at += spirv[at] >> 16) {
        const uint32_t op = spirv[at] & 0xffffu;
        if (op == 248) others = false;   // OpLabel
        if (op == 245 && others) return false;   // OpPhi
        others |= op != 248 && op != 245;
    }
    return true;
}

void execute(const Words& code, const Words& expected, uint64_t address, uint32_t wave = 64,
             ComputeShaderConfig launch = fixture::config()) {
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
    ASSERT_TRUE(phis_come_first(item.spirv));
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

TEST(LostScalarWords, AnArmThatComparesIntoANumberReplacesIt) {
    for (const uint32_t wave : {32u, 64u})
        for (const bool second_arm : {false, true}) {
            SCOPED_TRACE(testing::Message() << "wave " << wave << ", second arm " << second_arm);
            const uint64_t address = 0x5586000800ull + uint64_t{wave} * 4 + (second_arm ? 2u : 0u);
            Words masks = lane_plus(0x3fffffff);
            for (uint32_t lane = wave; lane < 64; ++lane) masks[lane] = lane;
            execute(number_or_mask(10, second_arm), masks, address, wave);
            execute(number_or_mask(11, second_arm), lane_plus(7), address + 1, wave);
        }
}

TEST(LostScalarWords, ALoopTakesTheMaskThatEntersIt) {
    execute(mask_enters_loop(), lane_plus(0x3fffffff + 1), 0x5586000a00ull);
}

TEST(LostScalarWords, ALoopLeavesWithTheMaskOfACompareInAnIfOfItsBody) {
    execute(compare_nested_in_loop(), lane_plus(0x3fffffff), 0x5586000b00ull);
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

// s42 and vcc_hi are written where bit 13 of s0 is set, and their difference is taken either way. A
// select on the same bit takes it, or five. Silent Hill 2's cluster culling computes its vertex count
// so, in an indirect dispatch.
TEST(LostScalarWords, ASelectLeavesTheDifferenceOfRegistersThatWereNeverLoaded) {
    const Words code{
        0xbe9e0380u,   // s30 = 0
        0xbf06821eu, 0xbf850004u,   // a loop with two ways out: s_cmp_eq_u32 s30, 2
        0x811e811eu,   // s30 = s30 + 1
        0xbf068000u, 0xbf850001u,   // s_cmp_eq_u32 s0, 0
        0xbf82fffau, 0x8715ff00u, 0x00002000u, 0xbf840002u,   // s21 = s0 & 0x2000; s_cbranch_scc0
        0x902a9000u, 0x996b8000u,   // s42 = s0 >> 16; vcc_hi = s0 & 0xffff
        0x80a52a6bu,   // s37 = vcc_hi - s42
        0xbeea0385u,   // vcc_lo = 5
        0xbf078015u, 0x85226a25u,   // s34 = s21 != 0 ? s37 : vcc_lo
        0x4a020022u,   // v1 = s34 + v0
        0xe0702000u, 0x80020100u, 0xbf810000u,
    };
    auto launch = fixture::config();
    launch.mask_words_retry = true;
    launch.dispatch_launch.known &=
        ~(ComputeDispatchLaunchState::kDimX | ComputeDispatchLaunchState::kDimY |
          ComputeDispatchLaunchState::kDimZ);
    launch.dispatch_launch.dimensions = {};
    launch.user_sgprs[0] = 0x00032007u;
    execute(code, lane_plus(0x2004), 0x5586000c00ull, 64, launch);
    launch.user_sgprs[0] = 7;
    execute(code, lane_plus(5), 0x5586000c01ull, 64, launch);
}
