// float_mode.cpp -- declares the launch FLOAT_MODE of the finished module (float_mode_support.hpp).
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/ir/lower/launch_float_mode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <set>
#include <utility>

namespace prosper::gpu {

void SpirvCompute::realize_float_mode() {
    const ir::LaunchFloatMode launch = ir::launch_float_mode(*this);
    const FloatModeRequest request{
        launch.mode_available, launch.mode,      computes_in_f32(code, glsl), uses_half_floats,
        rounds_through_pack,   t_v2h_cache != 0, converts_half_formats};
    FloatModePlan plan = plan_float_mode(request, requested_float_mode_support());
    std::set<uint32_t> capabilities;
    if (t_f64_cache) capabilities.insert(kModeDenormPreserve);   // t_f64() declared it, width 64
    if (float32_rte_declared) capabilities.insert(kModeRoundingRte);
    for (const auto& [mode, width] : plan.declarations) {
        if (float32_rte_declared && mode == kModeRoundingRte && width == 32) continue;
        if (t_f64_cache && mode == kModeDenormPreserve && width == 64) continue;
        if (capabilities.insert(mode).second)
            put(caps, Op_Capability, {float_mode_capability(mode)});
        declare_float_controls_extension();
        put(exec, Op_ExecutionMode, {f_main, mode, width});
    }
    if (plan.half_specials) {
        if (!float_controls_declared && !t_f64_cache)
            put(caps, Op_Capability, {Cap_SignedZeroInfNanPreserve});
        declare_float_controls_extension();
        put(exec, Op_ExecutionMode, {f_main, EM_SignedZeroInfNanPreserve, 16});
    }
    float_mode_verdict = {launch.mode_available, launch.mode, std::move(plan.missing)};
}

// The half of an f32 in the low 16 bits, by the launch FLOAT_MODE's 16-bit rounding and denormal
// fields (V_CVT_F16_F32 and every half result). OpFConvert obeys the declared execution modes;
// PackHalf2x16 has a driver-chosen rounding, so it is the fallback, and the verdict names it.
uint32_t SpirvCompute::pack_half_lo(uint32_t fbits) {
    uses_half_floats = true;
    if (!(requested_float_mode_support() & kFloatConvert16)) {
        rounds_through_pack = true;
        return pack_half_low_word(fbits);
    }
    constexpr uint32_t kCapFloat16 = 9, kOpFConvert = 115;
    if (!t_v2h_cache) {
        put(caps, Op_Capability, {kCapFloat16});
        t_half = id();
        put(types, Op_TypeFloat, {t_half, 16});
        t_v2h_cache = id();
        put(types, Op_TypeVector, {t_v2h_cache, t_half, 2});
        half_zero = id();
        put(types, Op_Constant, {t_half, half_zero, 0});
    }
    const uint32_t half = id();
    put(code, kOpFConvert, {t_half, half, bcf(fbits)});
    const uint32_t pair = id();
    put(code, Op_CompositeConstruct, {t_v2h_cache, pair, half, half_zero});
    const uint32_t word = id();
    // No transport decoration: that contract is about an f32 word, and this source is two halves,
    // which SignedZeroInfNanPreserve 16 covers.
    put(code, Op_Bitcast, {t_u32, word, pair});
    return word;
}

}   // namespace prosper::gpu
