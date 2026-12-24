// Execute the same declared-bank boundary on hardware, including both halves of Wave64.
#include "fixtures/allocated_movrels.hpp"
#include "fixtures/compute_runner.h"
#include "gpu/recompiler/dispatcher/validity_source.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <gtest/gtest.h>
#include <cstdint>
#include <cstddef>
#include <vector>
namespace fixture = prosper::test::allocated_movrels;
TEST(AllocatedMovrelsGpu, CurrentVgprZeroAndInRangeSourcesExecuteOnNativeWave64) {
    if (!prosper::test::default_compute_required_subgroup_supported(64, 64))
        GTEST_SKIP() << "native Wave64 compute unavailable";
    for (uint32_t offset : {0u, 6u, 22u, 23u, UINT32_MAX}) {
        for (bool rewrite : {false, true}) {
            SCOPED_TRACE(offset);
            SCOPED_TRACE(rewrite);
            const auto module = fixture::compile(offset, 64, rewrite);
            ASSERT_FALSE(module.empty());
            std::vector<uint32_t> output;
            prosper::test::run_compute(
                module, {0.0f}, 64, 1, {}, std::vector<uint32_t>(64, 0xdeadbeefu), &output, 64,
                nullptr, nullptr, nullptr, 64, nullptr, fixture::config(offset).user_sgprs);
            EXPECT_EQ(output, fixture::expected(offset, 64, rewrite));
        }
    }
}

TEST(AllocatedMovrelsGpu, RelativePaddingWritesSurviveTheNativeDispatcher) {
    if (!prosper::test::default_compute_required_subgroup_supported(64, 64))
        GTEST_SKIP() << "native Wave64 compute unavailable";
    for (uint32_t offset : {20u, 22u, 23u}) {
        const auto module = fixture::compile(offset, 64, false, true);
        ASSERT_FALSE(module.empty());
        std::vector<uint32_t> output;
        prosper::test::run_compute(
            module, {0.0f}, 64, 1, {}, std::vector<uint32_t>(64, 0xdeadbeefu), &output, 64, nullptr,
            nullptr, nullptr, 64, nullptr, fixture::config(offset).user_sgprs);
        EXPECT_EQ(output,
                  offset < 23 ? std::vector<uint32_t>(64, 105u) : fixture::expected(offset, 64));
    }
}

TEST(AllocatedMovrelsGpu, DsAddressAndWideDataFitTheDeclaredBank) {
    if (!prosper::test::default_compute_required_subgroup_supported(64, 64))
        GTEST_SKIP() << "native Wave64 compute unavailable";
    auto c = fixture::config(0);
    c.lds_bytes = 512;
    for (bool wide : {false, true}) {
        const auto resources = fixture::ds_table(wide);
        const auto words = fixture::ds_boundary(wide);
        const auto module =
            prosper::gpu::recompile_compute(words.data(), words.size(), &resources, c);
        ASSERT_FALSE(module.empty()) << wide;
        std::vector<uint32_t> expected(std::size_t{64} * (wide ? 2u : 1u), 7u);
        if (wide)
            for (std::size_t i = 1; i < expected.size(); i += 2) expected[i] = 13;
        std::vector<uint32_t> output;
        prosper::test::run_compute(module, {0.0f}, 64, 1, {},
                                   std::vector<uint32_t>(expected.size(), 0xdeadbeefu), &output, 64,
                                   nullptr, nullptr, nullptr, 64, nullptr, c.user_sgprs);
        EXPECT_EQ(output, expected);
    }
}

// v[10 .. 13] = v0 + index for the first (v0 & 3) + 1 of them, each read back into v7 = 3 * v7 + it;
// v7 += v14 (100) + v13. The loop's V_CMPX bounds the index, so no other register is written or named.
TEST(AllocatedMovrelsGpu, ABoundedIndexReachesOnlyItsRegisters) {
    if (!prosper::test::default_compute_required_subgroup_supported(64, 64))
        GTEST_SKIP() << "native Wave64 compute unavailable";
    const std::vector<uint32_t> words = {
        0x36120083u, 0x4a121281u, 0x7e140280u, 0x7e160280u, 0x7e180280u, 0x7e1a0280u,
        0x7e1c02ffu, 0x00000064u, 0x7e0e0280u, 0xbe94047eu, 0xbe8e0380u, 0x7da2120eu,
        0xbf880006u, 0x4a10000eu, 0xbefc030eu, 0xbf800000u, 0x7e148508u,   // v_movreld v10, v8
        0x810e810eu, 0xbf82fff8u, 0xbefe0414u, 0xbe8e0380u, 0x7da2120eu, 0xbf880007u,
        0xbefc030eu, 0xbf800000u, 0x7e10870au,   // v_movrels v8, v10
        0x160e0e83u, 0x4a0e1107u, 0x810e810eu, 0xbf82fff7u, 0xbefe0414u, 0x4a0e1d07u,
        0x4a0e1b07u, 0xe0702000u, 0x80020700u, 0xbf810000u};
    std::vector<uint32_t> expected(64);
    for (uint32_t lane = 0; lane < 64; ++lane) {
        const uint32_t count = (lane & 3) + 1;
        for (uint32_t index = 0; index < count; ++index)
            expected[lane] = 3 * expected[lane] + lane + index;
        expected[lane] += 100 + (count == 4 ? lane + 3 : 0);
    }
    const auto resources = prosper::test::arbitrary_placeholder::table();
    const auto config = fixture::config(0);
    const prosper::gpu::dispatcher::ValiditySourceScope scope(
        prosper::gpu::dispatcher::ValiditySource::Analysis);
    const auto module =
        prosper::gpu::recompile_compute(words.data(), words.size(), &resources, config);
    ASSERT_FALSE(module.empty());
    EXPECT_GT(scope.regions, 0u) << "only the dispatcher asks for the bounds";
    std::vector<uint32_t> output;
    prosper::test::run_compute(module, {0.0f}, 64, 1, {}, std::vector<uint32_t>(64, 0xdeadbeefu),
                               &output, 64, nullptr, nullptr, nullptr, 64, nullptr,
                               config.user_sgprs);
    EXPECT_EQ(output, expected);
}
