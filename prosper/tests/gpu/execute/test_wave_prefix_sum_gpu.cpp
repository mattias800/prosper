// Sums over the active lanes of a wave, as the PS5 shader compiler writes them.
// Silent Hill 2 has them in its largest compute programs (0x4ac11d1000 and its siblings): every lane is
// switched on for the sum, an inactive one gives 0, and the last active lane has the total.
#include "fixtures/allocated_movrels.hpp"
#include "fixtures/compute_runner.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

namespace fixture = prosper::test::allocated_movrels;

constexpr uint32_t kLanes = 128;

std::vector<uint32_t> run(const std::vector<uint32_t>& program, uint64_t address,
                          uint32_t wave_size = 64) {
    const auto resources = prosper::test::arbitrary_placeholder::table();
    auto config = fixture::config(0, wave_size);
    config.local_x = kLanes;
    config.mask_words_retry = true;   // as the live backend asks for
    prosper::test::complete_compute_launch(config);
    const auto module =
        prosper::gpu::recompile_compute(program.data(), program.size(), &resources, config,
                                        {prosper::gpu::RecompileDiagnosticStage::Compute, address});
    EXPECT_FALSE(module.empty()) << prosper::gpu::last_terminal_reject_reason(address);
    std::vector<uint32_t> output;
    if (!module.empty())
        prosper::test::run_compute(
            module, {0.0f}, kLanes, 1, {}, std::vector<uint32_t>(kLanes, 0xdeadbeefu), &output,
            kLanes, nullptr, nullptr, nullptr, wave_size, nullptr, config.user_sgprs);
    return output;
}

// Active: (lane & 3) != 0 and lane < 23 in the first wave, < 55 in the second, so the last active lane
// is in another half of EXEC each time. v3 = lane + 1 there. v9 = its inclusive prefix sum, v8 = v9 +
// the total, taken from the last active lane behind a barrier; the first active lane adds 0x10000.
// s18 = that lane's v8. v10 = v3, or 0 in an inactive lane, plus its left neighbour in the row, under
// an EXEC made from the saved mask. Stores v8 + s18 + v10, or 0 in an inactive lane.
TEST(WavePrefixSumGpu, InactiveLanesGiveZeroAndTheLastActiveOneTheTotal) {
    if (!prosper::test::default_compute_required_subgroup_supported(64, kLanes))
        GTEST_SKIP() << "native Wave64 compute unavailable";
    const auto output = run(
        {0x7e020280u, 0x360e00bfu, 0x36040083u, 0x7daa0480u, 0x2c160081u, 0x361616a0u, 0x4a161697u,
         0x7da21707u, 0xbf88002bu, 0x4a060e81u, 0xbeea167eu, 0x7e100280u, 0x80966abfu, 0x80907e80u,
         0x82917f80u, 0xbeea287eu, 0x02120680u, 0x4a1212fau, 0xff011109u, 0x4a1212fau, 0xff011209u,
         0x4a1212fau, 0xff011409u, 0x4a1212fau, 0xff011809u, 0xd7781004u, 0x03058309u, 0x4a1208fau,
         0xaf00e409u, 0x92fea0a0u, 0xd7600012u, 0x00013f09u, 0x4a121212u, 0xbefe046au, 0xbf8a0000u,
         0xd760006au, 0x00002d09u, 0x4a10126au, 0xbe982410u, 0xbf880002u, 0x4a1010ffu, 0x00010000u,
         0xbefe0418u, 0x7e240508u, 0xbeea2818u, 0x02140680u, 0x4a1414fau, 0xff01110au, 0xbefe046au,
         0x4a161412u, 0x7da2170au, 0x4a021708u, 0xbefe04c1u, 0xbf8a0000u, 0xe0702000u, 0x80020100u,
         0xbf810000u},
        0x64001);
    std::vector<uint32_t> expected;
    for (uint32_t wave = 0; wave < 2; ++wave) {
        const auto value = [&](uint32_t lane) {
            return lane % 4 && lane < 23 + 32 * wave ? lane + 1 : 0;
        };
        uint32_t total = 0, prefix = 0;
        for (uint32_t lane = 0; lane < 64; ++lane) total += value(lane);
        const uint32_t first = total + value(1) + 0x10000;
        for (uint32_t lane = 0; lane < 64; ++lane) {
            prefix += value(lane);
            const uint32_t pair = value(lane) + (lane % 16 ? value(lane - 1) : 0);
            const uint32_t sum = lane == 1 ? first : total + prefix;
            expected.push_back(value(lane) ? sum + first + pair : 0);
        }
    }
    EXPECT_EQ(output, expected);
}

// Three passes: EXEC = the lanes below 40 in the first wave, below 41 in the second; v1 += 7 when EXEC
// equals the number 2^40 - 1, else 9.
TEST(WavePrefixSumGpu, ExecIsComparedAsANumberInADispatcher) {
    if (!prosper::test::default_compute_required_subgroup_supported(64, kLanes))
        GTEST_SKIP() << "native Wave64 compute unavailable";
    const auto output = run(
        {0x360e00bfu, 0x2c040086u, 0x4a0404a8u, 0x7e020280u, 0xbe830380u, 0x928480a8u, 0x7da20507u,
         0xbf008103u, 0xbf850001u, 0xbf8a0000u, 0xbf12047eu, 0x85148987u, 0xbefe04c1u, 0x4a020214u,
         0xbf8a0000u, 0x81038103u, 0xbf048303u, 0xbf85fff3u, 0xe0702000u, 0x80020100u, 0xbf810000u},
        0x64003);
    std::vector<uint32_t> expected(64, 21);
    expected.resize(kLanes, 27);
    EXPECT_EQ(output, expected);
}

// For s3 = 0 .. 2: s[26:27] = the lanes with (lane & 7) > s3; v1 += 0x10000 and a barrier unless s3 == 1;
// v3 = how many of those lanes are below this one, but s27 is overwritten, with the wave's first
// thread, between the two halves of the count; v1 += v3 + s27; barrier. Stores v1.
TEST(WavePrefixSumGpu, HalfAMaskIsCountedAfterTheOtherHalfIsGone) {
    if (!prosper::test::default_compute_required_subgroup_supported(64, kLanes))
        GTEST_SKIP() << "native Wave64 compute unavailable";
    const auto output =
        run({0x7e020280u, 0x36040087u, 0xbe830380u, 0xd4c1001au, 0x00020403u, 0xbf008103u,
             0xbf850003u, 0x4a0202ffu, 0x00010000u, 0xbf8a0000u, 0xd7660003u, 0x0001001bu,
             0x7e360500u, 0xd7650003u, 0x0002061au, 0x4a06061bu, 0x4a020701u, 0xbf8a0000u,
             0x81038103u, 0xbf048303u, 0xbf85ffeeu, 0xe0702000u, 0x80020100u, 0xbf810000u},
            0x64002);
    std::vector<uint32_t> expected;
    for (uint32_t wave = 0; wave < 2; ++wave)
        for (uint32_t lane = 0; lane < 64; ++lane) {
            uint32_t sum = 2 * 0x10000;
            for (uint32_t pass = 0; pass < 3; ++pass) {
                sum += 64 * wave;
                for (uint32_t below = 0; below < lane; ++below) sum += (below & 7) > pass;
            }
            expected.push_back(sum);
        }
    EXPECT_EQ(output, expected);
}

// The same sum in Wave32: the total of the first row is added to the second one alone, from another
// register (DPP16 ROW_MASK 0x2). Stores lane + 1 summed over the lanes with (lane & 3) != 0 up to this
// one, or 0 in the others.
TEST(WavePrefixSumGpu, OneRowsTotalIsAddedToTheRowItsMaskNames) {
    if (!prosper::test::default_compute_required_subgroup_supported(32, kLanes))
        GTEST_SKIP() << "native Wave32 compute unavailable";
    const auto output = run(
        {0x7e020280u, 0x36040083u, 0x360e009fu, 0x7daa0480u, 0xbf880012u, 0x4a060e81u, 0xbeea407eu,
         0x02140680u, 0x4a1414fau, 0xff01110au, 0x4a1414fau, 0xff01120au, 0x4a1414fau, 0xff01140au,
         0x4a1414fau, 0xff01180au, 0xd7781009u, 0x0305830au, 0xbefe036au, 0x4a1414fau, 0x2f00e409u,
         0xbf8a0000u, 0x7e02030au, 0xbefe03c1u, 0xe0702000u, 0x80020100u, 0xbf810000u},
        0x32001, 32);
    std::vector<uint32_t> expected;
    for (uint32_t wave = 0; wave < kLanes / 32; ++wave)
        for (uint32_t lane = 0, prefix = 0; lane < 32; ++lane) {
            prefix += lane % 4 ? lane + 1 : 0;
            expected.push_back(lane % 4 ? prefix : 0);
        }
    EXPECT_EQ(output, expected);
}

// Every element of the buffer starts as its own number. For s3 = 0 .. 2, in the lanes with (lane & 3) > s3:
// v18 = 5, but in the first of them what an atomic add of 0x100 to its own element returns; VCC_LO = v18
// of the first lane, read after EXEC is widened again; v1 += (lane & 63) + VCC_LO. Silent Hill 2's
// 0x4940f0c300 takes the slots of an append buffer this way. Stores v1.
TEST(WavePrefixSumGpu, TheFirstLanesWordIsReadAfterExecIsWidened) {
    if (!prosper::test::default_compute_required_subgroup_supported(64, kLanes))
        GTEST_SKIP() << "native Wave64 compute unavailable";
    const auto output = run(
        {0x7e28023cu, 0x7d842914u, 0x7e020280u, 0x360e00bfu, 0x36040083u, 0xbe830380u, 0xe0702000u,
         0x80020000u, 0xbf8a0000u, 0xbf018103u, 0xbf840001u, 0xbf8a0000u, 0xbefe04c1u, 0x7d820403u,
         0xbe9a246au, 0xbf88000eu, 0x7e240285u, 0xbeea047eu, 0x80967e80u, 0x82976b80u, 0xbe962416u,
         0xbf880004u, 0x7e2402ffu, 0x00000100u, 0xe0c86000u, 0x80021200u, 0xbefe0416u, 0x7ed40512u,
         0xd76d0001u, 0x01aa0f01u, 0xbefe041au, 0xbf8a0000u, 0x81038103u, 0xbf048303u, 0xbf85ffe6u,
         0xbefe04c1u, 0xe0702000u, 0x80020100u, 0xbf810000u},
        0x64004);
    std::vector<uint32_t> expected;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        uint32_t sum = 0;
        for (uint32_t pass = 0; pass < lane % 4; ++pass)
            sum += lane % 64 + lane / 64 * 64 + pass + 1;
        expected.push_back(sum);
    }
    EXPECT_EQ(output, expected);
}

// Every element of the buffer starts as its own number. For s3 = 0 .. 2, the lanes with (lane & 3) > s3 load
// theirs into v23, add it to v1 and take it again with an atomic add of 0; the others keep the v23 they
// have. Silent Hill 2's 0x4a010b0000 loads in such a loop.
TEST(WavePrefixSumGpu, ALoadInALoopLeavesTheOtherLanesTheirWord) {
    if (!prosper::test::default_compute_required_subgroup_supported(64, kLanes))
        GTEST_SKIP() << "native Wave64 compute unavailable";
    const auto output = run(
        {0x7e28023cu, 0x7d842914u, 0x7e020280u, 0x36040083u, 0xbe830380u, 0xe0702000u, 0x80020000u,
         0xbf8a0000u, 0xbf018103u, 0xbf840001u, 0xbf8a0000u, 0xbefe04c1u, 0x7d820403u, 0xbe9a246au,
         0xbf880006u, 0xe0302000u, 0x80021700u, 0x4a022f01u, 0x7e2e0280u, 0xe0c86000u, 0x80021700u,
         0xbefe041au, 0xbf8a0000u, 0x81038103u, 0xbf048303u, 0xbf85ffeeu, 0xbefe04c1u, 0xbf8a0000u,
         0xe0702000u, 0x80020100u, 0xbf810000u},
        0x64005);
    std::vector<uint32_t> expected(kLanes);
    for (uint32_t lane = 0; lane < kLanes; ++lane) expected[lane] = lane * (lane % 4);
    EXPECT_EQ(output, expected);
}

}   // namespace
