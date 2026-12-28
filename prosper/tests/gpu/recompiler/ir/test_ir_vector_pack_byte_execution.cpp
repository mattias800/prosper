// V_CVT_PK_U8_F32 in emitted SPIR-V. The expected bytes were read back from an AMD GPU
// (tools/re/isa_probe), not derived from the implementation.
#include "gpu/recompiler/ir/ops/vector_pack_byte.hpp"
#include "gpu/recompiler/ir/ops/vector_ternary_integer.hpp"
#include "gpu/recompiler/ir/eval.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <gtest/gtest.h>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>
using namespace prosper::gpu;
using namespace prosper::gpu::ir;
using namespace prosper::test::ir;
namespace {
std::vector<uint32_t> words(uint32_t neg = 0, uint32_t abs = 0) {
    return {0xd55e0000u | kVdst | (abs << 8),
            (256u + kVsrc0) | ((256u + kVsrc1) << 9) | ((256u + kVsrc2) << 18) | (neg << 29)};
}
struct Example {
    float value;
    uint32_t index, old, want;
};
constexpr Example kExamples[] = {
    {0.5f, 0, 0, 0},
    {0.75f, 0, 0, 1},
    {1.5f, 0, 0, 2},
    {2.5f, 0, 0, 2},
    {2.99f, 0, 0, 3},
    {254.5f, 0, 0, 254},
    {254.9f, 0, 0, 255},
    {255.4f, 0, 0, 255},
    {300.0f, 0, 0, 255},
    {-0.4f, 0, 0, 0},
    {-1.0f, 0, 0, 0},
    {9.0f, 1, 0xffffffffu, 0xffff09ffu},
    {9.0f, 7, 0xffffffffu, 0x09ffffffu},
    {9.0f, 258, 0, 0x00090000u},
};
LaneInputs inputs() {
    auto in = lane_inputs(5243);
    for (size_t lane = 0; lane < in.lanes(); ++lane) {
        const Example& x = kExamples[lane % std::size(kExamples)];
        in.s0[lane] = std::bit_cast<uint32_t>(x.value);
        in.s1[lane] = x.index;
        in.s2.push_back(x.old);
    }
    return in;
}
}   // namespace
TEST(IrVectorPackByteExecution, MatchesTheHardwareInBothWaves) {
    const auto* def = find_vector_pack_byte_op(Rdna2Format::VOP3, 0x15e);
    ASSERT_NE(def, nullptr);
    const auto in = inputs();
    for (const uint32_t wave : {64u, 32u}) {
        const auto run = run_vector_op_per_lane(words(), in, wave);
        ASSERT_TRUE(run.error.empty()) << run.error;
        ASSERT_EQ(run.d.size(), in.lanes());
        for (size_t lane = 0; lane < in.lanes(); ++lane) {
            const Example& x = kExamples[lane % std::size(kExamples)];
            EXPECT_EQ(run.d[lane], in.active[lane] ? x.want : in.old_d[lane]) << x.value;
            EXPECT_EQ(eval_ternary_integer_op(*def, {in.s0[lane], in.s1[lane], in.s2[lane]}),
                      Known(x.want))
                << x.value;
        }
    }
}
TEST(IrVectorPackByteExecution, OnlyTheFloatTakesTheFloatModifiers) {
    auto in = inputs();
    for (size_t lane = 0; lane < in.lanes(); ++lane) {
        in.s0[lane] = std::bit_cast<uint32_t>(-9.0f);
        in.s1[lane] = 1;
        in.s2[lane] = 0x80000000u;
    }
    for (const auto& code : {words(/*neg=*/1), words(0, /*abs=*/1)}) {
        const auto run = run_vector_op_per_lane(code, in, 64);
        ASSERT_TRUE(run.error.empty()) << run.error;
        for (size_t lane = 0; lane < in.lanes(); ++lane)
            EXPECT_EQ(run.d[lane], in.active[lane] ? 0x80000900u : in.old_d[lane]);
    }
}
