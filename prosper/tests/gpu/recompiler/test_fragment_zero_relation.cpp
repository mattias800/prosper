// The restated relation must equal the flushed relation against zero for every Float32 word, on a device
// that flushes subnormal operands and on one that keeps them (#5604).
#include "gpu/recompiler/spirv_fragment_zero_relation.hpp"
#include <gtest/gtest.h>
#include <bit>
#include <cmath>
#include <cstdint>

namespace {
using prosper::gpu::flush_invariant_zero_relation;

float flushed(uint32_t word) {
    return std::bit_cast<float>((word & 0x7f800000U) ? word : word & 0x80000000U);
}

bool relate(uint32_t opcode, float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return (opcode & 1U) != 0;   // odd opcodes are unordered
    switch (opcode & ~1U) {
        case 184: return a < b;
        case 186: return a > b;
        case 188: return a <= b;
        default: return a >= b;
    }
}

void check(uint32_t word) {
    for (uint32_t opcode = 184; opcode <= 191; ++opcode)
        for (const bool zero_on_right : {true, false}) {
            const auto restated = flush_invariant_zero_relation(opcode, zero_on_right);
            if (!restated) {
                ADD_FAILURE() << opcode << " is not restated";
                return;
            }
            const auto evaluate = [&](uint32_t op, float value, float other) {
                return zero_on_right ? relate(op, value, other) : relate(op, other, value);
            };
            const bool expected = evaluate(opcode, flushed(word), 0.0F);
            const float bound = std::bit_cast<float>(restated->bound);
            ASSERT_EQ(evaluate(restated->opcode, flushed(word), bound), expected)
                << opcode << " flushing " << std::hex << word;
            ASSERT_EQ(evaluate(restated->opcode, std::bit_cast<float>(word), bound), expected)
                << opcode << " keeping " << std::hex << word;
        }
}

TEST(FragmentZeroRelation, EveryWordNearAnEdgeAgrees) {
    // Both zeros, the subnormal and normal boundary, infinities, NaNs.
    for (const uint32_t edge : {0U, 0x00800000U, 0x7f800000U, 0x7fc00000U})
        for (const uint32_t sign : {0U, 0x80000000U})
            for (uint32_t offset = 0; offset < 4096; ++offset) {
                check(sign | ((edge + offset) & 0x7fffffffU));
                check(sign | ((edge - offset) & 0x7fffffffU));
            }
}

TEST(FragmentZeroRelation, WordsAcrossTheWholeRangeAgree) {
    for (uint64_t word = 0; word <= 0xffffffffULL; word += 65521)
        check(static_cast<uint32_t>(word));
}

TEST(FragmentZeroRelation, EqualityAndIntegerRelationsAreNotRestated) {
    for (const uint32_t opcode : {170U, 172U, 176U, 180U, 181U, 182U, 183U, 192U})
        EXPECT_FALSE(flush_invariant_zero_relation(opcode, true)) << opcode;
}
}   // namespace
