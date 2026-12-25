// Exact bounded finite half FMA; no floating-point intermediate is rounded.
#pragma once
#include "gpu/recompiler/ir/ir.hpp"
#include "gpu/recompiler/ir/eval.hpp"
#include <array>
#include <cstdint>
namespace prosper::gpu {
struct SpirvCompute;
}
namespace prosper::gpu::ir {
class Builder;
struct HalfFmaFiniteResult {
    Value bits;
    Value eligible;
};
HalfFmaFiniteResult build_half_fma_finite(Builder& ir, Value a, Value b, Value c);
// The same contract in a dozen operations, for a module that rounds f32 sums and conversions to half
// to nearest even and keeps half denormals. Three facts carry it: the product of two halves is exact
// in f32, the rounding error of an f32 sum is itself an f32, and a sum rounded to odd keeps what the
// final rounding to 11 bits needs to know.
HalfFmaFiniteResult build_half_fma_round_to_odd(Builder& ir, Value a, Value b, Value c);
// CLAMP of a finite nonzero half, on its bits: negative gives +0, above 1.0 gives 1.0. Only an
// eligible kernel result may be passed; zeros, infinities and NaNs are not defined here.
Value clamp_finite_half(Builder& ir, Value bits);
// Returns raw half bits and eligibility, in that order. No guest folder gains a new domain.
std::array<Known, 2> eval_half_fma_finite(Known a, Known b, Known c);
// With `clamp`, the returned bits are clamp_finite_half of the kernel's; eligibility is the kernel's.
// `float_modes`: the module makes the promises build_half_fma_round_to_odd needs.
std::array<uint32_t, 2> emit_half_fma_finite(SpirvCompute& b, uint32_t a, uint32_t c, uint32_t d,
                                             bool clamp, bool float_modes);
}   // namespace prosper::gpu::ir
