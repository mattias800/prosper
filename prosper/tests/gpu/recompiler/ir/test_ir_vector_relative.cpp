// V_MOVRELS_B32 and V_MOVRELD_B32 (ir/ops/vector_relative.hpp): AMD 70648 6.6 adds M0 to the VGPR
// number. Each M0 is run through the recompiler per lane, under partial EXEC in both waves.
#include "gpu/recompiler/ir/eval.hpp"
#include "gpu/recompiler/ir/ops/vector_relative.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

using namespace prosper::gpu::ir;
using namespace prosper::test::ir;
namespace {
uint32_t m0(uint32_t value) {
    return 0xbefc0380u + value;   // s_mov_b32 m0, value
}
constexpr uint32_t kMovreld = 0x42, kMovrels = 0x43;

template <class Expected>
void check(const std::vector<uint32_t>& words, const Expected& expected) {
    for (const uint32_t wave : {64u, 32u}) {
        const LaneInputs in = lane_inputs(0x77e1 + wave);
        const LaneRun run = run_vector_op_per_lane(words, in, wave);
        ASSERT_TRUE(run.error.empty()) << run.error;
        ASSERT_EQ(run.d.size(), in.lanes());
        for (size_t lane = 0; lane < in.lanes(); ++lane)
            ASSERT_EQ(run.d[lane], in.active[lane] ? expected(in, lane) : in.old_d[lane])
                << "wave " << wave << " lane " << lane;
    }
}
}   // namespace

TEST(IrVectorRelative, EvaluationPicksTheWordM0Names) {
    Block block;
    Builder ir(block);
    const Value index = ir.input(Type::U32);
    const std::array<Value, 3> words{ir.c32(0xaa), ir.c32(0xbb), ir.c32(0xcc)};
    const std::array<uint32_t, 3> offsets{0, 2, 7};
    const Value read = movrels_b32(ir, index, offsets, words);
    const Value write = movreld_b32(ir, index, 2, ir.c32(0x11), ir.c32(0x22));
    const auto at = [&](Known m, Value v) {
        return evaluate(block, std::vector<Known>{m})[v.index];
    };
    EXPECT_EQ(at(0u, read), Known(0xaau));
    EXPECT_EQ(at(2u, read), Known(0xbbu));
    EXPECT_EQ(at(7u, read), Known(0xccu));
    EXPECT_EQ(at(1u, read), Known(0u)) << "no word has this offset";
    EXPECT_EQ(at(2u, write), Known(0x11u));
    EXPECT_EQ(at(3u, write), Known(0x22u));
    EXPECT_EQ(at(0x80000002u, write), Known(0x22u)) << "the offset is a whole word";
    EXPECT_FALSE(at(std::nullopt, read));
    EXPECT_FALSE(at(std::nullopt, write));
}

TEST(IrVectorRelative, MovrelsReadsTheRegisterM0Names) {
    // v_movrels_b32 v1, v2
    check({m0(0), vop1(kMovrels)}, [](const LaneInputs& in, size_t l) { return in.s0[l]; });
    check({m0(1), vop1(kMovrels)}, [](const LaneInputs& in, size_t l) { return in.s1[l]; });
    check({m0(2), vop1(kMovrels)}, [](const LaneInputs&, size_t) { return 1u; });   // v4
}

TEST(IrVectorRelative, MovreldWritesOnlyTheRegisterM0Names) {
    // v_movreld_b32 v1, v2, then v_mov_b32 v1, v3 to see v3
    const uint32_t write = vop1(kMovreld), see_v3 = vop1(0x01, kVdst, 256 + kVsrc1);
    check({m0(0), write}, [](const LaneInputs& in, size_t l) { return in.s0[l]; });
    check({m0(2), write}, [](const LaneInputs& in, size_t l) { return in.old_d[l]; });
    check({m0(2), write, see_v3}, [](const LaneInputs& in, size_t l) { return in.s0[l]; });
    check({m0(1), write, see_v3}, [](const LaneInputs& in, size_t l) { return in.s1[l]; });
}
