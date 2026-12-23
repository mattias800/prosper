// float_specials.cpp -- what the launch DX10_CLAMP and IEEE_MODE decide about a NaN.
// AMD 70648 3.5 (MODE bits 8 and 9) and the V_MIN/V_MAX tables of 12.7. NaN is tested on the bits:
// no SPIR-V float instruction promises to keep a signaling NaN apart from a quiet one.
#include "gpu/recompiler/ir/lower/launch_float_mode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <cstdint>

namespace prosper::gpu {
namespace {
constexpr uint32_t kMagnitude = 0x7fffffffu, kInfinity = 0x7f800000u, kQuiet = 0x00400000u;

uint32_t magnitude(SpirvCompute& b, uint32_t bits) {
    return b.ibin(Op_BitwiseAnd, bits, b.uconst(kMagnitude));
}

// min or max, then the operand that wins as a signaling NaN: S0 before S1.
uint32_t with_ieee(SpirvCompute& b, uint32_t instruction, uint32_t s0, uint32_t s1) {
    uint32_t result = b.fext2(instruction, s0, s1);
    if (!ir::launch_float_mode(b).ieee) return result;
    for (const uint32_t source : {s1, s0}) {
        // The signaling NaNs are the magnitudes between infinity and the first quiet NaN.
        const uint32_t above = b.ibin(Op_ISub, magnitude(b, source), b.uconst(kInfinity + 1));
        const uint32_t signaling = b.ucmp(Op_ULessThan, above, b.uconst(kQuiet - 1));
        result = b.sel(signaling, b.ibin(Op_BitwiseOr, source, b.uconst(kQuiet)), result);
    }
    return result;
}
}   // namespace

uint32_t SpirvCompute::clamp01(uint32_t x) {
    // NMax(NaN, 0) is 0, so the clamp alone is the DX10_CLAMP=1 answer.
    const uint32_t clamped =
        fext2(Glsl_NMin, fext2(Glsl_NMax, x, bcu(fconstf(0.0f))), bcu(fconstf(1.0f)));
    if (ir::launch_float_mode(*this).dx10_clamp) return clamped;
    return sel(ucmp(Op_UGreaterThan, magnitude(*this, x), uconst(kInfinity)), x, clamped);
}

uint32_t SpirvCompute::guest_min(uint32_t a, uint32_t b) {
    return with_ieee(*this, Glsl_NMin, a, b);
}
uint32_t SpirvCompute::guest_max(uint32_t a, uint32_t b) {
    return with_ieee(*this, Glsl_NMax, a, b);
}

uint32_t SpirvCompute::unpack_half_extremum(uint32_t dword, uint32_t which) {
    const uint32_t value = unpack_half(dword, which);
    if (!ir::launch_float_mode(*this).ieee) return value;
    // A half NaN widened by its bits: the quiet bit of a half is the quiet bit of the f32.
    const uint32_t half = bfe_u(dword, uconst(which * 16), uconst(16));
    const uint32_t sign =
        ibin(Op_ShiftLeftLogical, ibin(Op_BitwiseAnd, half, uconst(0x8000u)), uconst(16));
    const uint32_t payload =
        ibin(Op_ShiftLeftLogical, ibin(Op_BitwiseAnd, half, uconst(0x3ffu)), uconst(13));
    const uint32_t nan = ibin(Op_BitwiseOr, ibin(Op_BitwiseOr, sign, uconst(kInfinity)), payload);
    const uint32_t is_nan = ucmp(
        Op_UGreaterThan, ibin(Op_BitwiseAnd, half, uconst(0x7fffu)), uconst(0x7c00u));
    return sel(is_nan, nan, value);
}

}   // namespace prosper::gpu
