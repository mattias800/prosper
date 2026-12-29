// v_cmp_class_f16 sorts the raw bits of a half into the ten IEEE classes. The expected class comes
// from the C library's view of the same half.
#include "gpu/recompiler/ir/ops/vector_compare.hpp"
#include "vector_compare_harness.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <iterator>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::gpu::ir;
using namespace prosper::test::ir;

namespace {
uint32_t expected_class(uint32_t half) {
    const bool negative = (half & 0x8000u) != 0;
    const int exponent = static_cast<int>((half >> 10) & 0x1fu);
    const double mantissa = half & 0x3ffu;
    if (exponent == 31 && mantissa != 0) return (half & 0x200u) ? 2u : 1u;
    const double value = exponent == 31  ? HUGE_VAL
                         : exponent == 0 ? std::ldexp(mantissa, -24)
                                         : std::ldexp(1024.0 + mantissa, exponent - 25);
    if (std::isinf(value)) return negative ? 4u : 512u;
    if (value == 0.0) return negative ? 32u : 64u;
    const bool normal = value >= std::ldexp(1.0, -14);
    return normal ? (negative ? 8u : 256u) : (negative ? 16u : 128u);
}

constexpr uint32_t kHalves[] = {0x7c01u, 0x7e00u, 0xfc00u, 0xbc00u, 0x8001u, 0x8000u, 0x0000u,
                                0x0001u, 0x3c00u, 0x7c00u, 0x7dffu, 0xffffu, 0xfdffu, 0xfbffu,
                                0x83ffu, 0x03ffu, 0x0400u, 0x8400u, 0x7bffu};

// Half `high` of each source holds the case; the other half holds something of another class.
LaneInputs half_inputs(bool high) {
    auto in = lane_inputs(0x5339);
    for (size_t lane = 0; lane < in.lanes(); ++lane) {
        const uint32_t half = kHalves[lane % std::size(kHalves)];
        const uint32_t other = kHalves[(lane + 5) % std::size(kHalves)];
        in.s0[lane] = high ? (half << 16) | other : (other << 16) | half;
        const uint32_t mask = lane % 3 == 0 ? expected_class(half) : 1u << (lane % 10);
        in.s1[lane] = mask | 0xfc000000u;   // the bits above the class mask say nothing
    }
    return in;
}

void check(const std::vector<uint32_t>& words, Form form, uint32_t wave, bool high = false,
           bool abs = false, bool neg = false) {
    const LaneInputs in = half_inputs(high);
    const auto run = run_vector_op_per_lane(words, in, wave);
    ASSERT_TRUE(run.error.empty()) << run.error;
    ASSERT_EQ(run.d.size(), in.lanes());
    for (size_t lane = 0; lane < in.lanes(); ++lane) {
        uint32_t half = high ? in.s0[lane] >> 16 : in.s0[lane] & 0xffffu;
        if (abs) half &= 0x7fffu;
        if (neg) half ^= 0x8000u;
        const bool test = (expected_class(half) & in.s1[lane]) != 0;
        ASSERT_EQ(run.d[lane], expected_mask_read(form, in.active[lane], test, in.old_d[lane]))
            << "form " << int(form) << " wave " << wave << " lane " << lane << std::hex << " half "
            << half << " mask " << in.s1[lane];
    }
}
}   // namespace

TEST(IrVectorCompareClassF16Execution, EveryFormTestsTheLowHalf) {
    for (const Form form : kForms)
        for (const uint32_t wave : {64u, 32u}) check(compare_program(0x8f, form), form, wave);
}

TEST(IrVectorCompareClassF16Execution, TheSignIsChangedInTheRawBits) {
    for (const uint32_t modifiers : {1u, 2u, 3u}) {
        const bool abs = (modifiers & 1u) != 0, neg = (modifiers & 2u) != 0;
        check(compare_program(0x8f, Form::Vop3Vcc, abs, neg), Form::Vop3Vcc, 64, false, abs, neg);
    }
}

// Onimusha: v_cmpx_class_f16_sdwa -|v2|, 56 src0_sel:WORD_1.
TEST(IrVectorCompareClassF16Execution, SdwaTestsTheHighHalf) {
    for (const uint32_t modifiers : {0u, 3u}) {
        const uint32_t control = kVsrc0 | (5u << 16) | (modifiers << 20) | (6u << 24);
        const std::vector<uint32_t> words = {0x7c000000u | (0x9fu << 17) | (kVsrc1 << 9) | 0xf9u,
                                             control, 0x7e020281u};
        check(words, Form::CmpxVopc, 64, true, modifiers != 0, modifiers != 0);
    }
}
