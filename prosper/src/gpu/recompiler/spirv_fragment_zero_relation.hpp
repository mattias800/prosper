#pragma once
#include <cstdint>
#include <optional>

namespace prosper::gpu {

// A Float32 relation against zero, restated against a bound of the smallest normal magnitude.
struct FragmentZeroRelation {
    uint32_t opcode = 0;
    uint32_t bound = 0;   // replaces the zero operand
};

// `x > 0.0` depends on whether the device flushes a subnormal x, which a device may leave unspecified.
// `x >= 2^-126` gives the answer of the flushing device on every device: no subnormal reaches the bound,
// flushed or not, and every other word compares with it as it does with zero. NaN keeps the
// ordered/unordered result because the relation keeps its kind. Equality with zero has no such bound.
constexpr std::optional<FragmentZeroRelation> flush_invariant_zero_relation(uint32_t opcode,
                                                                            bool zero_on_right) {
    // FOrdLessThan .. FUnordGreaterThanEqual. Strict and non-strict twins differ in this one bit.
    if (opcode < 184 || opcode > 191) return std::nullopt;
    const bool less = (opcode & ~5U) == 184;   // LessThan, LessThanEqual
    const bool strict = (opcode & 4U) == 0;   // LessThan, GreaterThan
    // x < 0 and x >= 0 divide the line below zero, x > 0 and x <= 0 above it; swapping sides mirrors it.
    const bool above = (less != strict) == zero_on_right;
    return FragmentZeroRelation{opcode ^ 4U, above ? 0x00800000U : 0x80800000U};
}

}   // namespace prosper::gpu
