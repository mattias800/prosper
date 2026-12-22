// S_BITSET0/1_B32 (ir/ops/scalar_bit_write.hpp): one bit of SDST changes, named by S0[4:0].
#include "gpu/recompiler/ir/eval.hpp"
#include "gpu/recompiler/ir/ops/scalar_bit_write.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace prosper::gpu::ir;
using namespace prosper::test::ir;
namespace {
struct Case {
    uint32_t old, selector, cleared, set;
};
// Worked by hand; a selector of 32 or more uses its low five bits.
const std::vector<Case> kCases = {
    {0x00000000u, 0, 0x00000000u, 0x00000001u},  {0xffffffffu, 0, 0xfffffffeu, 0xffffffffu},
    {0x80000001u, 31, 0x00000001u, 0x80000001u}, {0x12345678u, 5, 0x12345658u, 0x12345678u},
    {0x12345678u, 32, 0x12345678u, 0x12345679u}, {0x0000ffffu, 0xffffffe8u, 0x0000feffu, 0xffffu},
};
Known value(Known old, Known selector, bool set) {
    Block block;
    Builder ir(block);
    const Value d = bitset_b32(ir, ir.input(Type::U32), [&] { return ir.input(Type::U32); }, set);
    return evaluate(block, std::vector<Known>{old, selector})[d.index];
}
}   // namespace

TEST(IrScalarBitWrite, EvaluationMatchesHandWorkedWords) {
    for (const Case& c : kCases) {
        EXPECT_EQ(value(c.old, c.selector, false), Known(c.cleared)) << c.old << " " << c.selector;
        EXPECT_EQ(value(c.old, c.selector, true), Known(c.set)) << c.old << " " << c.selector;
    }
    EXPECT_FALSE(value(std::nullopt, 1u, true));
    EXPECT_FALSE(value(1u, std::nullopt, true));
}

TEST(IrScalarBitWrite, TheRecompiledInstructionUpdatesItsDestinationInPlace) {
    for (const Case& c : kCases)
        for (const bool set : {false, true}) {
            // s_mov_b32 s4, old; s_mov_b32 s5, selector; s_bitset s4, s5; v_mov_b32 v1, s4
            const std::vector<uint32_t> words = {0xbe8403ffu,
                                                 c.old,
                                                 0xbe8503ffu,
                                                 c.selector,
                                                 0xbe840005u | (set ? 0x1du : 0x1bu) << 8,
                                                 vop1(0x01, kVdst, 4)};
            const LaneInputs in = lane_inputs(0x91);
            const LaneRun run = run_vector_op_per_lane(words, in);
            ASSERT_TRUE(run.error.empty()) << run.error;
            for (size_t lane = 0; lane < in.lanes(); ++lane)
                ASSERT_EQ(run.d.at(lane),
                          in.active[lane] ? (set ? c.set : c.cleared) : in.old_d[lane])
                    << "set=" << set << " old=" << c.old << " lane " << lane;
        }
}
