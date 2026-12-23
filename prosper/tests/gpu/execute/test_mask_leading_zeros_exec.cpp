// S_FLBIT_I32_B64 of a wave mask on the device: the clear bits above the mask's last lane, -1 for an
// empty mask. The guest's 64-bit mask exists only as one Bool per lane, so this is a wave reduction
// like S_BCNT1 and S_FF1, in the native and in the portable dispatcher.
#include "fixtures/compute_runner.h"
#include "gpu/recompiler/dispatcher/dispatcher_matrix.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace {
namespace matrix = prosper::test::dispatcher;
using matrix::Words;

constexpr uint32_t kWave = 64, kInputs = 8, kOutputs = 12;

// Lanes with v1 != 0 form the mask. v4 = flbit of the saved pair, v5 = of EXEC, v6 = of VCC,
// v7 = of EXEC narrowed to the mask, v8 = 1 when SCC outlived the reductions.
Words program() {
    return {0xd4c5000au, 0x00010101u,   // v_cmp_ne_u32 s[10:11], v1, 0
            0x7d8a0280u,   // v_cmp_ne_u32 vcc, 0, v1
            0xbf068080u,   // s_cmp_eq_u32 0, 0
            0xbe84160au, 0xbe85167eu, 0xbe86166au,   // s4, s5, s6 = flbit s[10:11], exec, vcc
            0x850e8081u,   // s_cselect_b32 s14, 1, 0
            0xbe8c240au,   // s_and_saveexec_b64 s[12:13], s[10:11]
            0xbe87167eu,   // s7 = flbit exec
            0xbefe040cu,   // s_mov_b64 exec, s[12:13]
            0x7e080204u, 0x7e0a0205u, 0x7e0c0206u, 0x7e0e0207u, 0x7e10020eu, 0xbf810000u};
}

uint32_t leading(uint64_t mask) {
    return mask ? static_cast<uint32_t>(std::countl_zero(mask)) : UINT32_MAX;
}

Words run(const Words& module, const std::vector<uint64_t>& masks, const matrix::Variant& variant) {
    std::vector<float> input(masks.size() * kWave * kInputs);
    for (size_t lane = 0; lane < masks.size() * kWave; ++lane)
        input[lane * kInputs + 1] =
            std::bit_cast<float>(static_cast<uint32_t>(masks[lane / kWave] >> (lane % kWave)) & 1u);
    const auto lanes = static_cast<uint32_t>(masks.size()) * kWave;
    Words words;
    for (const float value :
         prosper::test::run_compute(module, input, lanes, lanes * kOutputs, {}, {}, nullptr,
                                    variant.lanes, nullptr, nullptr, nullptr, variant.native))
        words.push_back(std::bit_cast<uint32_t>(value));
    return words;
}

void check(const matrix::Variant& variant) {
    if (variant.native &&
        !prosper::test::default_compute_required_subgroup_supported(variant.native, variant.lanes))
        GTEST_SKIP() << "no Vulkan device with a required subgroup of 64";
    const auto compiled = matrix::compile_compute(program(), variant);
    ASSERT_FALSE(compiled.module.empty()) << compiled.rejection;
    if (!variant.native)
        EXPECT_TRUE(compiled.reached.contains(prosper::gpu::ir::cfg::ServiceKind::MaskReduction));
    const std::vector<uint64_t> masks{0,           1,           1ull << 31, 1ull << 32,
                                      1ull << 63,  ~0ull,       0xffffffff, 0x00f0000000000001,
                                      0x80000001u, 0x7ull << 40};
    const auto got = run(compiled.module, masks, variant);
    if (got.empty()) GTEST_SKIP() << "no Vulkan compute device";
    for (size_t wave = 0; wave < masks.size(); ++wave) {
        // compile_compute's padded launch runs the first 100 invocations.
        const uint64_t exec = !variant.partial ? ~0ull
                              : wave == 0      ? ~0ull
                              : wave == 1      ? (1ull << 36) - 1
                                               : 0;
        if (!exec) break;
        const uint64_t mask = masks[wave] & exec;
        const uint32_t want = leading(mask);
        for (uint32_t lane = 0; lane < kWave; ++lane) {
            if (!(exec >> lane & 1)) continue;
            SCOPED_TRACE(testing::Message() << "wave " << wave << " lane " << lane);
            const uint32_t* const v = &got[(wave * kWave + lane) * kOutputs];
            EXPECT_EQ(v[4], want);
            EXPECT_EQ(v[5], leading(exec));
            EXPECT_EQ(v[6], want);
            EXPECT_EQ(v[7], want);
            EXPECT_EQ(v[8], 1u);
        }
    }
}

TEST(MaskLeadingZeros, NativeWave) {
    check({.wave = 64, .native = 64, .lanes = 64});
}
TEST(MaskLeadingZeros, PortableWave) {
    check({.wave = 64, .native = 0, .lanes = 64});
}
TEST(MaskLeadingZeros, PortableWorkgroupOfTwoWaves) {
    check({.wave = 64, .native = 0, .lanes = 128});
}
TEST(MaskLeadingZeros, LanesOutsideThePaddedLaunchDoNotCount) {
    check({.wave = 64, .native = 64, .lanes = 64, .partial = true});
}

}   // namespace
