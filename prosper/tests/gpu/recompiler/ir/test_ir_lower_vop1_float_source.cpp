// The relocated input stage stays before conversion and defers packed-half modifiers until
// unpacking. Real SDWA conversions pin its placement with independent, hand-worked answers.
#include "gpu/recompiler/ir/lower/vop1_float_source.hpp"
#include "gpu/recompiler/ir/lowering_fixture.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include <gtest/gtest.h>
#include <cstdint>
using namespace prosper::gpu;
using namespace prosper::test::ir;
TEST(IrLowerVop1FloatSource, UnmodifiedSourceKeepsItsSsaAndInstructionStream) {
    LoweringFixture t;
    Rdna2Inst in{};
    in.fmt = Rdna2Format::VOP1;
    in.opcode = 0x07;
    auto source = t.b.uconst(0xbfe00000);
    const auto before = source;
    const auto words = t.code_words();
    ir::lower_vop1_float_source(t.b, in, source);
    EXPECT_EQ(source, before);
    EXPECT_EQ(t.code_words(), words);
}
TEST(IrLowerVop1FloatSource, PackedHalfModifiersWaitForTheHalfUnpack) {
    LoweringFixture t;
    Rdna2Inst in{};
    in.fmt = Rdna2Format::VOP1;
    in.opcode = 0x0b;
    in.src_abs[0] = in.src_neg[0] = true;
    auto source = t.b.uconst(0x3c00bf00);
    const auto before = source;
    const auto words = t.code_words();
    ir::lower_vop1_float_source(t.b, in, source);
    EXPECT_EQ(source, before);
    EXPECT_EQ(t.code_words(), words);
}
TEST(IrLowerVop1FloatSource, SdwaFloatToIntegerAppliesAbsThenNegPerActiveLane) {
    for (uint32_t op : {0x07u, 0x08u})
        for (bool absolute : {false, true})
            for (bool negative : {false, true})
                for (uint32_t wave : {32u, 64u}) {
                    auto in = lane_inputs(411);
                    for (size_t lane = 0; lane < in.lanes(); ++lane)
                        in.s0[lane] = lane & 1 ? 0xbfe00000 : 0x3fe00000; // +/-1.75
                    const auto run = run_vector_op_per_lane(
                        {vop1(op, kVdst, 249), kVsrc0 | (6u << 8) | (6u << 16) |
                                                   (uint32_t(negative) << 20) |
                                                   (uint32_t(absolute) << 21)},
                        in, wave);
                    ASSERT_TRUE(run.error.empty()) << run.error;
                    ASSERT_EQ(run.d.size(), in.lanes());
                    for (size_t lane = 0; lane < in.lanes(); ++lane) {
                        const bool sign = ((lane & 1) && !absolute) != negative;
                        const uint32_t want = sign ? (op == 0x08 ? UINT32_MAX : 0) : 1;
                        EXPECT_EQ(run.d[lane], in.active[lane] ? want : in.old_d[lane]);
                    }
                }
}
// The Blood of Dawnwalker 0x2b40021000 pc 834: v_sqrt_f16_sdwa v17, |v6|. The sign is bit 15 of the
// selected half, so changing bit 31 of the register would miss the low half and hit the high one.
TEST(IrLowerVop1FloatSource, HalfUnaryOperationsModifyTheHalfTheySelect) {
    constexpr uint32_t kFloorF16 = 0x5b, kSdwa = 249;
    for (const bool high : {false, true})
        for (const bool absolute : {false, true})
            for (const bool negative : {false, true})
                for (const uint32_t wave : {32u, 64u}) {
                    SCOPED_TRACE(testing::Message() << high << absolute << negative << wave);
                    auto in = lane_inputs(412);
                    for (size_t lane = 0; lane < in.lanes(); ++lane)
                        in.s0[lane] = lane & 1 ? 0x3e00be00 : 0xbe003e00;   // the halves are +/-1.5
                    const uint32_t modifiers =
                        kVsrc0 | (negative ? 1u << 20 : 0u) | (absolute ? 1u << 21 : 0u);
                    // DWORD to DWORD, zero-filled; or WORD_1 to WORD_1 with UNUSED_PRESERVE.
                    const uint32_t selects =
                        high ? (5u << 8) | (2u << 11) | (5u << 16) : (6u << 8) | (6u << 16);
                    const auto run = run_vector_op_per_lane(
                        {vop1(kFloorF16, kVdst, kSdwa), modifiers | selects}, in, wave, true);
                    ASSERT_TRUE(run.error.empty()) << run.error;
                    ASSERT_EQ(run.d.size(), in.lanes());
                    for (size_t lane = 0; lane < in.lanes(); ++lane) {
                        const bool minus = ((((lane & 1) != 0) != high) && !absolute) != negative;
                        const uint32_t floor = minus ? 0xc000 : 0x3c00;   // -2 or 1
                        const uint32_t old = in.old_d[lane];
                        const uint32_t want = high ? (old & 0xffff) | (floor << 16) : floor;
                        EXPECT_EQ(run.d[lane], in.active[lane] ? want : old) << "lane " << lane;
                    }
                }
}
// The same program, pc 868: v_cvt_u16_f16_sdwa v3, v3 dst_sel:DWORD dst_unused:UNUSED_PAD.
TEST(IrLowerVop1FloatSource, AHalfConversionToAWholeRegisterZeroFills) {
    constexpr uint32_t kCvtU16F16 = 0x52, kCvtI16F16 = 0x53, kSdwa = 249;
    constexpr uint32_t kWholeToWhole = kVsrc0 | (6u << 8) | (6u << 16);
    auto in = lane_inputs(413);
    for (size_t lane = 0; lane < in.lanes(); ++lane)
        in.s0[lane] = lane & 1 ? 0x3c004300 : 0x3c00c300;   // the low half is +/-3.5
    for (const uint32_t op : {kCvtU16F16, kCvtI16F16}) {
        const auto run =
            run_vector_op_per_lane({vop1(op, kVdst, kSdwa), kWholeToWhole}, in, 64, true);
        ASSERT_TRUE(run.error.empty()) << run.error;
        ASSERT_EQ(run.d.size(), in.lanes());
        for (size_t lane = 0; lane < in.lanes(); ++lane) {
            const uint32_t negative = op == kCvtI16F16 ? 0xfffd : 0;   // -3, or clamped to 0
            const uint32_t want = lane & 1 ? 3 : negative;
            EXPECT_EQ(run.d[lane], in.active[lane] ? want : in.old_d[lane]) << "lane " << lane;
        }
        const auto modified = run_vector_op_per_lane(
            {vop1(op, kVdst, kSdwa), kWholeToWhole | (1u << 21)}, in, 64, true);
        EXPECT_FALSE(modified.error.empty()) << "ABS is not modelled for these";
    }
}
