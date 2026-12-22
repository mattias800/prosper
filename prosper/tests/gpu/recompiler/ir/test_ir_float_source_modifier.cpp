// ABS and NEG are sign-bit changes: hand-worked words, evaluated and run per lane through V_MOV_B32,
// the instruction whose result shows every bit of its modified source (#5281).
#include "fixtures/float_source_modifier.hpp"
#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/eval.hpp"
#include "gpu/recompiler/ir/ir.hpp"
#include "gpu/recompiler/ir/lowering_fixture.hpp"
#include "gpu/recompiler/ir/ops/float_source_modifier.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include <gtest/gtest.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
using namespace prosper::gpu;
using namespace prosper::gpu::ir;
using namespace prosper::test::ir;
using namespace prosper::test::float_source;
namespace {
using Build = Value (*)(Builder&, Value, bool, bool);
Known apply(Build build, uint32_t bits, bool absolute, bool negate) {
    Block block;
    Builder ir(block);
    const auto out = build(ir, ir.input(Type::U32), absolute, negate);
    return evaluate(block, std::array<Known, 1>{bits})[out.index];
}
}   // namespace
TEST(IrFloatSourceModifier, ChangesOnlyTheSignOfABinary32Word) {
    for (const auto& c : kCases) {
        EXPECT_EQ(apply(build_f32_source, c.bits, false, false), Known(c.bits));
        EXPECT_EQ(apply(build_f32_source, c.bits, false, true), Known(c.negated));
        EXPECT_EQ(apply(build_f32_source, c.bits, true, false), Known(c.absolute));
        // ABS comes first, so both together always give a set sign bit.
        EXPECT_EQ(apply(build_f32_source, c.bits, true, true), Known(c.absolute | 0x80000000u));
    }
}
TEST(IrFloatSourceModifier, ChangesOnlyTheSignOfABinary16Value) {
    EXPECT_EQ(apply(build_f16_source, 0x0000, false, true), Known(0x8000));
    EXPECT_EQ(apply(build_f16_source, 0x8000, false, true), Known(0x0000));
    EXPECT_EQ(apply(build_f16_source, 0xfc00, true, false), Known(0x7c00));   // -inf
    EXPECT_EQ(apply(build_f16_source, 0xfe01, true, false), Known(0x7e01));   // NaN payload
    EXPECT_EQ(apply(build_f16_source, 0x0001, false, true), Known(0x8001));   // subnormal
    EXPECT_EQ(apply(build_f16_source, 0x3c00, true, true), Known(0xbc00));
}
TEST(IrFloatSourceModifier, NoModifierEmitsNothing) {
    LoweringFixture t;
    const auto source = t.b.uconst(0x3f800000);
    const auto before = t.code_words();
    EXPECT_EQ(emit_f32_source(t.b, source, false, false), source);
    EXPECT_EQ(emit_f16_source(t.b, source, false, false), source);
    EXPECT_EQ(t.code_words(), before);
}
TEST(IrFloatSourceModifier, MoveKeepsEveryOtherBitPerLane) {
    const auto in = inputs();
    for (bool absolute : {false, true})
        for (bool negate : {false, true})
            for (uint32_t wave : {32u, 64u}) {
                const auto run =
                    run_vector_op_per_lane(vop1_words(0x01, absolute, negate), in, wave);
                ASSERT_TRUE(run.error.empty()) << run.error;
                ASSERT_EQ(run.d.size(), in.lanes());
                for (size_t lane = 0; lane < in.lanes(); ++lane)
                    EXPECT_EQ(run.d[lane], in.active[lane] ? expected_move(lane, absolute, negate)
                                                           : in.old_d[lane])
                        << "abs=" << absolute << " neg=" << negate << " lane=" << lane;
            }
}
TEST(IrFloatSourceModifier, AnIntegerVop2RefusesTheModifier) {
    // mul_u32_u24, min_i32, lshlrev_b32, and_b32, add_nc_u32. Bits 20, 21, 28 and 29 of the SDWA word
    // are SRC0_NEG, SRC0_ABS, SRC1_NEG and SRC1_ABS.
    for (uint32_t opcode : {0x0bu, 0x11u, 0x1au, 0x1bu, 0x25u})
        for (uint32_t bit : {0u, 20u, 21u, 28u, 29u}) {
            const uint32_t sdwa =
                kVsrc0 | (6u << 8) | (6u << 16) | (6u << 24) | (bit ? 1u << bit : 0u);
            const auto run =
                run_vector_op_per_lane({vop2(opcode, kVdst, 249, kVsrc1), sdwa}, inputs());
            if (!bit)
                EXPECT_TRUE(run.error.empty()) << "opcode " << opcode << ": " << run.error;
            else
                EXPECT_NE(run.error.find("vop2-source-modifier-without-float-source"),
                          std::string::npos)
                    << "opcode " << opcode << " bit " << bit << ": " << run.error;
        }
}
TEST(IrFloatSourceModifier, ASourceThatIsNotBinary32RefusesTheModifier) {
    // cvt_f32_i32, cvt_f32_u32, cvt_f32_ubyte0, not, movreld; none is a floating-point source.
    for (uint32_t opcode : {0x05u, 0x06u, 0x11u, 0x37u, 0x42u})
        for (bool absolute : {false, true}) {
            const auto run =
                run_vector_op_per_lane(vop1_words(opcode, absolute, !absolute), inputs());
            EXPECT_TRUE(run.d.empty()) << "opcode " << opcode;
            EXPECT_NE(run.error.find("vop1-source-modifier-without-f32-source"), std::string::npos)
                << "opcode " << opcode << ": " << run.error;
        }
    for (uint32_t opcode : {0x05u, 0x06u, 0x11u, 0x37u}) {
        const auto run = run_vector_op_per_lane(vop1_words(opcode, false, false), inputs());
        EXPECT_TRUE(run.error.empty()) << "opcode " << opcode << ": " << run.error;
    }
}
