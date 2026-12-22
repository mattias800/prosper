// DS_READ_ADDTID_B32 and DS_WRITE_ADDTID_B32 per lane through the recompiler. AMD 70648 10.4: the
// LDS address is the offset + M0[15:0] + 4 * the lane's number in its wave. The other side of each
// test is an ordinary DS access whose address the program computes, so an index that is wrong in the
// same way for both ADDTID opcodes cannot cancel out.
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>
using namespace prosper::test::ir;
namespace {
constexpr uint32_t kM0 = 0x00070020, kOffset = 0x10;   // M0's upper half is not part of the address
constexpr uint32_t kFirstWord = (0x20 + 0x10) / 4;
constexpr uint32_t kAllLanes = 0xbefe04c1, kNarrow = 0x7daa0880, kBarrier = 0xbf8a0000;
constexpr uint32_t kByteAddress = 6;
// With N lanes, lane L writes LDS word L from S0 and word N + L from S1; then EXEC narrows again.
std::vector<uint32_t> prologue(uint32_t lanes) {
    return {kAllLanes,
            0x34000082u | (kByteAddress << 17),   // v_lshlrev_b32 v6, 2, v0
            0xd8340000u,
            kByteAddress | (kVsrc0 << 8),   // ds_write_b32 v6, S0
            0xd8340000u | (lanes * 4),
            kByteAddress | (kVsrc1 << 8),   // ds_write_b32 v6, S1 offset:4*N
            kBarrier,
            0xbefc03ffu,
            kM0,   // s_mov_b32 m0, literal
            kNarrow};
}
LaneRun run(std::vector<uint32_t> tail, const LaneInputs& in, uint32_t wave) {
    const auto lanes = static_cast<uint32_t>(in.lanes());
    auto words = prologue(lanes);
    words.insert(words.end(), tail.begin(), tail.end());
    auto p = lane_program(words, lanes, wave);
    p.config.lds_bytes = 512;
    const auto module =
        prosper::gpu::recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
    if (module.empty()) return {{}, "refused"};
    bpermute_oracle::Interpreter vm(module);
    auto out = vm.run_buffers(lanes, {{3, lane_buffer(in)}}, 3);
    out.resize(lanes);
    return {out, vm.error};
}
LaneInputs first_lanes(uint32_t lanes) {
    auto in = lane_inputs(70648);
    for (auto* words : {&in.s0, &in.s1, &in.old_d}) words->resize(lanes);
    in.active.resize(lanes);
    return in;
}
}   // namespace
TEST(IrDsAddtidExecution, ReadTakesTheWordOfTheLanesNumberInItsWave) {
    const auto in = first_lanes(64);
    for (uint32_t wave : {64u, 32u}) {
        const auto got = run({0xdac40000u | kOffset, kVdst << 24}, in, wave);
        ASSERT_TRUE(got.error.empty()) << got.error;
        for (uint32_t lane = 0; lane < 64; ++lane) {
            const uint32_t word = kFirstWord + lane % wave;
            const uint32_t stored = word < 64 ? in.s0[word] : in.s1[word - 64];
            EXPECT_EQ(got.d[lane], in.active[lane] ? stored : in.old_d[lane])
                << "wave " << wave << " lane " << lane;
        }
    }
}
TEST(IrDsAddtidExecution, WriteChangesOnlyTheActiveLanesWords) {
    for (uint32_t wave : {64u, 32u}) {
        const auto in = first_lanes(wave);
        const auto got = run({0xdac00000u | kOffset, kVdst << 8, kAllLanes, kBarrier, 0xd8d80030u,
                              kByteAddress | (kVdst << 24)},   // ds_read_b32 v1, v6+48
                             in, wave);
        ASSERT_TRUE(got.error.empty()) << got.error;
        for (uint32_t lane = 0; lane < wave; ++lane) {
            const uint32_t word = kFirstWord + lane;
            const uint32_t before = word < wave ? in.s0[word] : in.s1[word - wave];
            EXPECT_EQ(got.d[lane], in.active[lane] ? in.old_d[lane] : before)
                << "wave " << wave << " lane " << lane;
        }
    }
}
