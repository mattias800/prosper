// s_barrier in a program that only the CFG dispatcher can hold: each wave of the group takes its own
// number of passes and gets to the barrier by its own route. Silent Hill 2 has several (compute
// program 0x47c0e99800: a loop with two barriers under a branch).
#include "fixtures/allocated_movrels.hpp"
#include "fixtures/compute_runner.h"
#include "fixtures/dispatcher_route.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

namespace fixture = prosper::test::allocated_movrels;

// s2 = the wave's index. For s3 = 0 .. 3 - s2: count s5 down from 3 * s2, LDS[lane] = 100 * s3 + lane;
// barrier; v6 += LDS[lane ^ 32], a word of the neighbouring wave; barrier. Stores v6.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization): runs before main, single-threaded
const std::vector<uint32_t> kProgram = {
    0x2c020085u, 0x7e040501u, 0xbefc03c1u, 0x7e0c0280u, 0x34040082u, 0x3a0600a0u,
    0x34060682u, 0xbe830380u, 0x81840284u, 0x93058302u, 0xbf068005u, 0xbf850002u,
    0x80858105u, 0xbf82fffcu, 0x9306ff03u, 0x00000064u, 0x4a080006u, 0xd8340000u,
    0x00000402u, 0xbf8a0000u, 0xd8d80000u, 0x05000003u, 0x4a0c0b06u, 0xbf8a0000u,
    0x81038103u, 0xbf0a0403u, 0xbf85ffeeu, 0xe0702000u, 0x80020600u, 0xbf810000u};

// All waves that still run go from barrier to barrier together. The words of one that ended stay.
std::vector<uint32_t> expected(uint32_t lanes, uint32_t neighbour) {
    std::vector<uint32_t> sums(lanes), shared(lanes);
    for (uint32_t pass = 0; pass < 4; ++pass) {
        const auto runs = [&](uint32_t lane) { return pass < 4 - lane / 32; };
        for (uint32_t lane = 0; lane < lanes; ++lane)
            if (runs(lane)) shared[lane] = 100 * pass + lane;
        for (uint32_t lane = 0; lane < lanes; ++lane)
            if (runs(lane)) sums[lane] += shared[lane ^ neighbour];
    }
    return sums;
}

TEST(DispatcherBarrierGpu, WavesWithTheirOwnRoutesMeetAtEveryBarrier) {
    if (!prosper::test::default_compute_required_subgroup_supported(32, 64))
        GTEST_SKIP() << "native Wave32 compute unavailable";
    const auto resources = prosper::test::arbitrary_placeholder::table();
    for (const uint32_t lanes : {32u, 64u, 128u})
        for (const uint32_t subgroup : {32u, 0u}) {
            SCOPED_TRACE(testing::Message() << lanes << " lanes, subgroup size " << subgroup);
            auto config = fixture::config(0, 32);
            // One wave has no neighbour: there the lane beside it.
            auto program = kProgram;
            const uint32_t neighbour = lanes == 32 ? 1 : 32;
            program[5] = 0x3a060080u + neighbour;   // v_xor_b32 v3, neighbour, v0
            config.local_x = lanes;
            config.native_subgroup_size = subgroup;
            config.lds_bytes = lanes * 4;
            prosper::test::complete_compute_launch(config);
            const auto module =
                prosper::gpu::recompile_compute(program.data(), program.size(), &resources, config);
            ASSERT_FALSE(module.empty());
            for (int run = 0; run < 8; ++run) {
                std::vector<uint32_t> output;
                prosper::test::run_compute(module, {0.0f}, lanes, 1, {},
                                           std::vector<uint32_t>(lanes, 0xdeadbeefu), &output,
                                           lanes, nullptr, nullptr, nullptr, subgroup, nullptr,
                                           config.user_sgprs);
                ASSERT_EQ(output, expected(lanes, neighbour));
            }
        }
}

// The same exchange under a branch that every wave of the group takes. With whole waves the
// structured form keeps it: Unreal's temporal upscaler has 84 barriers like this, and its dispatcher
// module ran for two seconds and lost the GPU.
TEST(DispatcherBarrierGpu, ABarrierUnderAScalarBranchNeedsNoDispatcherForWholeWaves) {
    if (!prosper::test::default_compute_required_subgroup_supported(32, 64))
        GTEST_SKIP() << "native Wave32 compute unavailable";
    // v7 = lane, by a select between equal values on v20, written half by half into a register that
    // nothing loaded: the structured form takes that only when it is asked a second time.
    // LDS[lane] = 100 + lane; if (wave index < 8) { barrier; v6 += LDS[lane ^ 32]; }. Then all lanes
    // add v7, under a branch on VCC. Stores v6.
    const std::vector<uint32_t> program = {
        0xd74b0014u, 0x04020100u, 0xd74b4014u, 0x04020100u, 0x7d842914u, 0x020e0100u,
        0x2c020085u, 0x7e040501u, 0xbefc03c1u, 0x7e0c0280u, 0x34040082u, 0x3a0600a0u,
        0x34060682u, 0xbe8603ffu, 0x00000064u, 0x4a080006u, 0xd8340000u, 0x00000402u,
        0xbf0a8802u, 0xbf840004u, 0xbf8a0000u, 0xd8d80000u, 0x05000003u, 0x4a0c0b06u,
        0x7d8a0080u, 0xbf860001u, 0x4a0c0f06u, 0xe0702000u, 0x80020600u, 0xbf810000u};
    const auto resources = prosper::test::arbitrary_placeholder::table();
    auto config = fixture::config(0, 32);
    config.local_x = 64;
    config.native_subgroup_size = 32;
    config.lds_bytes = 256;
    prosper::test::complete_compute_launch(config);
    const auto module =
        prosper::gpu::recompile_compute(program.data(), program.size(), &resources, config);
    ASSERT_FALSE(module.empty());
    EXPECT_FALSE(prosper::test::uses_dispatcher(module));
    std::vector<uint32_t> output, want(64);
    for (uint32_t lane = 0; lane < 64; ++lane) want[lane] = 100 + (lane ^ 32) + lane;
    prosper::test::run_compute(module, {0.0f}, 64, 1, {}, std::vector<uint32_t>(64, 0xdeadbeefu),
                               &output, 64, nullptr, nullptr, nullptr, 32, nullptr,
                               config.user_sgprs);
    EXPECT_EQ(output, want);
}

// A VGPR that is a spill store in one part of a loop and a vector in the next, and a spilled word whose
// SGPR holds a lane mask later. Silent Hill 2's compute program 0x4b0106d000 does both in Wave32.
// v22[0] = s2 + 5. For s3 = 0 .. 2: v20 = 3 * lane; v6 += 100 unless s3 == 1; v6 += 1000 * v22[0] +
// v20; the lanes with s3 < (lane & 3) add 0x100000 (the old EXEC waits in s16, which v22[0] came from);
// v20[1] = s3 + s2; barrier; v6 += 7 * v20[1]. Then an EXEC is stored in v22[0]: the
// lanes with (lane & 3) > 1 add 0x2000000, and all add 3. Stores v6.
TEST(DispatcherBarrierGpu, ASpillRegisterIsAVectorAgainAfterItsSpillEnds) {
    if (!prosper::test::default_compute_required_subgroup_supported(32, 64))
        GTEST_SKIP() << "native Wave32 compute unavailable";
    const std::vector<uint32_t> program = {
        0x2c020085u, 0x7e040501u, 0x7e0c0280u, 0x360e0083u, 0xbe830380u, 0x81108502u, 0xd7610016u,
        0x00010010u, 0xd5690014u, 0x00010700u, 0xbf068103u, 0xbf850002u, 0x4a0c0cffu, 0x00000064u,
        0xd760000eu, 0x00010116u, 0xd5690008u, 0x0001fe0eu, 0x000003e8u, 0x4a0c1106u, 0x4a0c2906u,
        0x7d820e03u, 0xbe903c6au, 0x4a0c0cffu, 0x00100000u, 0xbefe0310u, 0x81050203u, 0xd7610014u,
        0x00010205u, 0xbf8a0000u, 0xd760000eu, 0x00010314u, 0xd5690008u, 0x00010e0eu, 0x4a0c1106u,
        0x81038103u, 0xbf0a8303u, 0xbf85ffe2u, 0x7d820e81u, 0xbe903c6au, 0xd7610016u, 0x00010010u,
        0x4a0c0cffu, 0x02000000u, 0xbefe0310u, 0x4a0c0c83u, 0xe0702000u, 0x80020600u, 0xbf810000u};
    const auto resources = prosper::test::arbitrary_placeholder::table();
    auto config = fixture::config(0, 32);
    config.local_x = 64;
    prosper::test::complete_compute_launch(config);
    const auto module =
        prosper::gpu::recompile_compute(program.data(), program.size(), &resources, config,
                                        {prosper::gpu::RecompileDiagnosticStage::Compute, 0x32000});
    ASSERT_FALSE(module.empty()) << prosper::gpu::last_terminal_reject_reason(0x32000);
    std::vector<uint32_t> output, expected;
    for (uint32_t lane = 0; lane < 64; ++lane) {
        const uint32_t wave = lane / 32;
        uint32_t sum = 0;
        for (uint32_t pass = 0; pass < 3; ++pass)
            sum += (pass == 1 ? 0 : 100) + 1000 * (wave + 5) + 3 * lane +
                   (pass < (lane & 3) ? 0x100000 : 0) + 7 * (pass + wave);
        expected.push_back(sum + ((lane & 3) > 1 ? 0x2000000 : 0) + 3);
    }
    prosper::test::run_compute(module, {0.0f}, 64, 1, {}, std::vector<uint32_t>(64, 0xdeadbeefu),
                               &output, 64, nullptr, nullptr, nullptr, 32, nullptr,
                               config.user_sgprs);
    EXPECT_EQ(output, expected);
}

// VCC_LO holds a number on one path of the loop and a mask on the other, and `s_and_b32 vcc_lo, s2,
// vcc_lo` at its top reads both. Nothing but that instruction reads the result, so it needs no type.
// Silent Hill 2's compute program 0x4840f32000 does this. For s3 = 0 .. 2: v6 += 100, except for
// s3 == 1: v6 += (lane & 3) > 1 ? lane & 3 : 1.
TEST(DispatcherBarrierGpu, AnInstructionWhoseResultNothingUsesNeedsNoTypes) {
    if (!prosper::test::default_compute_required_subgroup_supported(32, 64))
        GTEST_SKIP() << "native Wave32 compute unavailable";
    const std::vector<uint32_t> program = {
        0x2c020085u, 0x7e040501u, 0x7e0c0280u, 0x360e0083u, 0xbe830380u, 0x7d820e80u,
        0x876a6a02u,   // loop: s_and_b32 vcc_lo, s2, vcc_lo
        0xbf068303u, 0xbf850009u,   // the last iteration only reads that result back
        0xbf068103u, 0xbf850004u, 0xbeea03ffu, 0x00000064u, 0x4a0c0c6au, 0xbf820003u,
        0x7d820e03u, 0x02100e81u, 0x4a0c1106u, 0xbf8a0000u, 0x81038103u, 0xbf0a8403u,
        0xbf85fff0u, 0xe0702000u, 0x80020600u, 0xbf810000u};
    const auto resources = prosper::test::arbitrary_placeholder::table();
    auto config = fixture::config(0, 32);
    config.local_x = 64;
    prosper::test::complete_compute_launch(config);
    const auto module =
        prosper::gpu::recompile_compute(program.data(), program.size(), &resources, config,
                                        {prosper::gpu::RecompileDiagnosticStage::Compute, 0x32100});
    ASSERT_FALSE(module.empty()) << prosper::gpu::last_terminal_reject_reason(0x32100);
    std::vector<uint32_t> output, expected;
    for (uint32_t lane = 0; lane < 64; ++lane)
        expected.push_back(200 + ((lane & 3) > 1 ? lane & 3 : 1));
    prosper::test::run_compute(module, {0.0f}, 64, 1, {}, std::vector<uint32_t>(64, 0xdeadbeefu),
                               &output, 64, nullptr, nullptr, nullptr, 32, nullptr,
                               config.user_sgprs);
    EXPECT_EQ(output, expected);
}

// v20[0] = s2 + 5; wave 1 then writes v20 as a vector, 7, and adds it to v6; v20[1] = s2 + 5; barrier;
// wave 0 adds v20[read]; barrier; v6 += v20[1]. Stores v6. Lane 1 is written after the vector on every
// path, lane 0 is not: rewriting one lane says nothing of another.
std::vector<uint32_t> one_lane_rewritten(uint32_t read) {
    return {0x2c020085u,
            0x7e040501u,   // s2 = the wave's index
            0x81058502u,
            0x7e0c0280u,
            0xd7610014u,
            0x00010005u,
            0xbf008102u,
            0xbf840002u,
            0x7e280287u,
            0x4a0c2906u,
            0xd7610014u,
            0x00010205u,
            0xbf8a0000u,
            0xbf008102u,
            0xbf850003u,
            0xd7600007u,   // v_readlane_b32 s7, v20, read
            0x00010114u + (read << 9),
            0x4a0c0c07u,
            0xbf8a0000u,
            0xd7600010u,
            0x00010314u,
            0x4a0c0c10u,
            0xe0702000u,
            0x80020600u,
            0xbf810000u};
}

TEST(DispatcherBarrierGpu, ARewrittenSpillLaneDoesNotBringBackItsNeighbours) {
    if (!prosper::test::default_compute_required_subgroup_supported(32, 64))
        GTEST_SKIP() << "native Wave32 compute unavailable";
    const auto resources = prosper::test::arbitrary_placeholder::table();
    auto config = fixture::config(0, 32);
    config.local_x = 64;
    prosper::test::complete_compute_launch(config);
    const auto compile = [&](uint32_t read, uint64_t address) {
        const auto program = one_lane_rewritten(read);
        return prosper::gpu::recompile_compute(
            program.data(), program.size(), &resources, config,
            {prosper::gpu::RecompileDiagnosticStage::Compute, address});
    };
    EXPECT_TRUE(compile(0, 0x32001).empty());
    EXPECT_NE(prosper::gpu::last_terminal_reject_reason(0x32001).find("invalidated-vgpr-lane-slot"),
              std::string::npos)
        << prosper::gpu::last_terminal_reject_reason(0x32001);

    const auto module = compile(1, 0x32002);
    ASSERT_FALSE(module.empty()) << prosper::gpu::last_terminal_reject_reason(0x32002);
    std::vector<uint32_t> output, expected;
    for (uint32_t lane = 0; lane < 64; ++lane) expected.push_back(lane < 32 ? 5 + 5 : 7 + 6);
    prosper::test::run_compute(module, {0.0f}, 64, 1, {}, std::vector<uint32_t>(64, 0xdeadbeefu),
                               &output, 64, nullptr, nullptr, nullptr, 32, nullptr,
                               config.user_sgprs);
    EXPECT_EQ(output, expected);
}

}   // namespace
