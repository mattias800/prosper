// float_mode.cpp -- declares the launch FLOAT_MODE of the finished module (float_mode_support.hpp).
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/ir/lower/launch_float_mode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace prosper::gpu {

void SpirvCompute::realize_float_mode() {
    const ir::LaunchFloatMode launch = ir::launch_float_mode(*this);
    const FloatModeRequest request{
        launch.mode_available, launch.mode,      computes_in_f32(code, glsl), uses_half_floats,
        rounds_through_pack,   t_v2h_cache != 0, converts_half_formats};
    const uint32_t support = requested_float_mode_support();
    // A published device that cannot flush (NVIDIA). FP_DENORM[0] clear flushes 32-bit inputs.
    if (support && !(support & kFloatFlush32) && launch.mode_available && !(launch.mode & 0x10))
        flush_amplified_f32_inputs();
    FloatModePlan plan = plan_float_mode(request, support);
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

// Flushes subnormal f32 inputs where one changes the answer beyond rounding: a relation, a divisor,
// a square root, a logarithm. Without the control a host may flush in one instruction and not in the
// next: NVIDIA's compare was measured reading a subnormal as zero and its reciprocal not, which
// broke `if (weight > 0) sum / weight` (#4059, Kena's black discs). Sums and products keep the host's
// behaviour: a subnormal vanishes in a normal sum, and a product needs a huge factor to lift one.
// The verdict still names the missing control.
void SpirvCompute::flush_amplified_f32_inputs() {
    constexpr uint32_t kOpBitcast = 124, kOpExtInst = 12, kLog = 28, kLog2 = 30, kSqrt = 31,
                       kInverseSqrt = 32;
    std::unordered_set<uint32_t> f32_values, u32_values;
    // An f32 cast and the word it was cast from.
    std::unordered_map<uint32_t, uint32_t> cast_words;
    std::unordered_set<uint32_t> normal_constants;   // casts of a literal that no flush changes
    std::vector<uint32_t> out;
    out.reserve(code.size() + code.size() / 8);
    const std::vector<uint32_t> source = std::move(code);
    code.clear();
    const uint32_t exponent = uconst(0x7f800000u), sign = uconst(0x80000000u), zero = uconst(0);
    const auto flushed = [&](uint32_t value) {
        // A constant, or another width. The vote proofs read a relation's literal side, so a cast
        // of one stays as it is.
        if (!f32_values.contains(value) || normal_constants.contains(value)) return value;
        const uint32_t high = id(), small = id(), signed_zero = id(), kept = id(), result = id();
        // The word itself where there is one: a vote proof does not follow a cast from f32.
        const auto word = cast_words.find(value);
        const uint32_t bits = word != cast_words.end() ? word->second : id();
        if (word == cast_words.end()) {
            put(out, kOpBitcast, {t_u32, bits, value});
            decorate_float_transport(bits);
        }
        put(out, Op_BitwiseAnd, {t_u32, high, bits, exponent});
        put(out, Op_IEqual, {t_bool, small, high, zero});
        put(out, Op_BitwiseAnd, {t_u32, signed_zero, bits, sign});
        put(out, Op_Select, {t_u32, kept, small, signed_zero, bits});
        put(out, kOpBitcast, {t_f32, result, kept});
        decorate_float_transport(result);   // the operand may be a NaN or an infinity
        return result;
    };
    for (size_t at = 0; at < source.size();) {
        const uint32_t length = source[at] >> 16, op = source[at] & 0xffffu;
        if (!length || length > source.size() - at) {   // unreadable: leave the rest alone
            out.insert(out.end(), source.begin() + at, source.end());
            break;
        }
        std::vector<uint32_t> words(source.begin() + at, source.begin() + at + length);
        if (op >= Op_FOrdEqual && op <= Op_FUnordGreaterThanEqual && length == 5) {
            words[3] = flushed(words[3]);
            words[4] = flushed(words[4]);
        } else if (op == Op_FDiv && length == 5) {
            words[4] = flushed(words[4]);
        } else if (op == kOpExtInst && length == 6 && words[3] == glsl &&
                   (words[4] == kLog || words[4] == kLog2 || words[4] == kSqrt ||
                    words[4] == kInverseSqrt)) {
            words[5] = flushed(words[5]);
        }
        // Function code names the f32 type only as a result type.
        if (length >= 3 && words[1] == t_f32) f32_values.insert(words[2]);
        if (length >= 3 && words[1] == t_u32) u32_values.insert(words[2]);
        if (op == kOpBitcast && length == 4 && words[1] == t_f32 && u32_values.contains(words[3]))
            cast_words.emplace(words[2], words[3]);
        uint32_t literal = 0;
        if (op == kOpBitcast && length == 4 && words[1] == t_f32 &&
            uconst_literal(words[3], &literal) &&
            ((literal & 0x7f800000u) || !(literal & 0x7fffffffu)))
            normal_constants.insert(words[2]);
        out.insert(out.end(), words.begin(), words.end());
        at += length;
    }
    code = std::move(out);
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
