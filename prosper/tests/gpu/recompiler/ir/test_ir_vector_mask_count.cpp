// V_MBCNT_LO/HI_U32_B32 over a mask word (ir/ops/vector_mask_count.hpp) against a bit-by-bit count
// of AMD 70648 12.12: evaluated for every lane, then executed per lane under partial EXEC.
#include "gpu/recompiler/ir/eval.hpp"
#include "gpu/recompiler/ir/ops/vector_mask_count.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace prosper::gpu::ir;
using namespace prosper::test::ir;
namespace {
// Bits of `mask`, the low or high half of the wave's mask, that belong to lanes below `lane`.
uint32_t model(uint32_t mask, uint32_t accumulator, uint32_t lane, bool lo) {
    for (uint32_t bit = 0; bit < 32; ++bit)
        accumulator += ((mask >> bit) & 1u) != 0 && (lo ? bit : bit + 32) < lane;
    return accumulator;
}
Known word(Known mask, Known accumulator, uint32_t lane, bool lo) {
    Block block;
    Builder ir(block);
    const Value m = ir.input(Type::U32), a = ir.input(Type::U32), l = ir.input(Type::U32);
    const Value d = mbcnt_word(ir, m, a, l, lo);
    return evaluate(block, std::vector<Known>{mask, accumulator, lane})[d.index];
}
Known all_ones(Known accumulator, uint32_t lane, bool lo) {
    Block block;
    Builder ir(block);
    const Value l = ir.input(Type::U32);
    const Value d = mbcnt_all_ones(ir, l, [&] { return ir.input(Type::U32); }, lo);
    return evaluate(block, std::vector<Known>{lane, accumulator})[d.index];
}
std::vector<uint32_t> mbcnt(bool lo, uint32_t src0) {
    return {(lo ? 0xd7650000u : 0xd7660000u) | kVdst, src0 | ((256u + kVsrc1) << 9)};
}
void check(uint32_t src0, bool data_mask) {
    for (const bool lo : {true, false})
        for (const uint32_t wave : {64u, 32u}) {
            const LaneInputs in = lane_inputs(0x3b61 + wave);
            const LaneRun run = run_vector_op_per_lane(mbcnt(lo, src0), in, wave);
            ASSERT_TRUE(run.error.empty()) << run.error;
            ASSERT_EQ(run.d.size(), in.lanes());
            for (uint32_t lane = 0; lane < in.lanes(); ++lane)
                ASSERT_EQ(run.d[lane], in.active[lane] ? model(data_mask ? in.s0[lane] : ~0u,
                                                               in.s1[lane], lane % wave, lo)
                                                       : in.old_d[lane])
                    << (lo ? "lo" : "hi") << " wave " << wave << " lane " << lane;
        }
}
}   // namespace

TEST(IrVectorMaskCount, EvaluationCountsTheBitsBelowEveryLane) {
    for (uint32_t lane = 0; lane < 64; ++lane)
        for (const bool lo : {true, false}) {
            for (const uint32_t mask : {0u, 1u, 0x80000000u, 0xffffffffu, 0xa5a50ff1u})
                EXPECT_EQ(word(mask, 0xfffffff0u, lane, lo),
                          Known(model(mask, 0xfffffff0u, lane, lo)))
                    << mask << " lane " << lane;
            EXPECT_EQ(all_ones(7u, lane, lo), Known(model(~0u, 7u, lane, lo))) << lane;
        }
    // Hand-worked: lanes 31, 32, 40 and 63 of a full mask.
    EXPECT_EQ(all_ones(0u, 31, true), Known(31u));
    EXPECT_EQ(all_ones(0u, 32, true), Known(32u));
    EXPECT_EQ(all_ones(0u, 40, true), Known(32u));
    EXPECT_EQ(all_ones(0u, 32, false), Known(0u));
    EXPECT_EQ(all_ones(0u, 63, false), Known(31u));
}

TEST(IrVectorMaskCount, AnUnknownMaskOrAccumulatorStaysUnknown) {
    EXPECT_FALSE(word(std::nullopt, 0u, 5, true));
    EXPECT_FALSE(word(1u, std::nullopt, 5, true));
    EXPECT_FALSE(all_ones(std::nullopt, 5, true));
}

TEST(IrVectorMaskCount, AllOnesFormGivesTheLaneNumberInBothWaves) {
    check(193, false);   // inline -1
}

TEST(IrVectorMaskCount, APerLaneMaskWordIsCountedAsData) {
    check(256 + kVsrc0, true);
}
