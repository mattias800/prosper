#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace prosper::gpu {

// What the vote lowering already knows about a module. `definitions` maps a result id to the word offset of
// its instruction; `exact_bitcasts` holds the FPFastMathMode None Int32/Float32 bitcasts it validated.
struct GuardedConversionInput {
    const std::vector<uint32_t>& words;
    const std::unordered_map<uint32_t, size_t>& definitions;
    const std::unordered_set<uint32_t>& exact_bitcasts;
    const std::unordered_set<uint32_t>& int32_types;
    const std::unordered_set<uint32_t>& float32_types;
    const std::unordered_set<uint32_t>& glsl_sets;
};

// If `result` is the saturating Float32-to-Int32 conversion the recompiler emits (SpirvCompute::cvt_f2i or
// cvt_f2u), the id of the Int32 word it converts; otherwise nothing.
//
// OpConvertFToU is undefined outside the integer range, so a uniform operand alone does not make its result
// uniform. The emitted form replaces NaN by zero and clamps before converting, which leaves the whole
// conversion a function of the word's bits: the same word gives the same integer in every lane. It holds
// whether or not a lane flushes subnormals. A subnormal truncates to 0; the only test it can flip is
// `x < 0`, which then chooses between 0 and -0; the saturation bounds are normal numbers.
//
// Requires SignedZeroInfNanPreserve for Float32, or the NaN test may be assumed away. The caller checks it.
std::optional<uint32_t> guarded_conversion_source(const GuardedConversionInput& input,
                                                  uint32_t result);

}   // namespace prosper::gpu
