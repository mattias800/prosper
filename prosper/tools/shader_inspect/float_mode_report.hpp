// --float-mode: the launch FLOAT_MODE, IEEE_MODE and DX10_CLAMP a recording kept for its stage, and
// how many instructions of the program each of them can change. Static counts of the guest words:
// they say what the mode reaches, not what a recompile emitted.
#pragma once

#include "gpu/diagnostics/refused_graphics_inputs.hpp"
#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string_view>
#include <vector>

namespace prosper::tools {

struct FloatModeCounts {
    // Instructions whose result FP_ROUND or FP_DENORM of that width can change.
    uint32_t f32_arithmetic = 0, f16_arithmetic = 0, f64_arithmetic = 0;
    uint32_t f32_minmax = 0, f16_minmax = 0, f32_compare = 0;
    uint32_t omod_f32 = 0, omod_f16 = 0, clamp = 0;
    uint32_t subnormal_literals = 0;   // of a 32-bit float instruction
};

inline FloatModeCounts float_mode_counts(const std::vector<uint32_t>& words) {
    FloatModeCounts counts;
    std::vector<gpu::Rdna2Inst> instructions;
    gpu::rdna2_walk(words.data(), words.size(), instructions);
    for (const auto& in : instructions) {
        const char* text = gpu::rdna2_instruction_effects(in).name;
        const std::string_view name = text ? text : "";
        if (!name.starts_with("v_")) continue;
        const auto has = [&](std::string_view part) {
            return name.find(part) != std::string_view::npos;
        };
        const bool half = has("_f16"), wide = has("_f64"), single = has("_f32");
        if (!half && !wide && !single) continue;
        if (has("_cmp")) {
            counts.f32_compare += single;
            continue;
        }
        const bool minmax = has("v_min") || has("v_max") || has("v_med3");
        // Conversions, rounding to integer, transcendentals and moves have their own rules.
        static constexpr std::initializer_list<std::string_view> kRounded = {
            "v_add_", "v_sub",   "v_mul_", "v_mac", "v_mad", "v_fma",
            "v_dot",  "v_ldexp", "v_sqrt", "v_rcp", "v_rsq", "v_div_"};
        const bool rounded = std::ranges::any_of(
            kRounded, [&](std::string_view prefix) { return name.starts_with(prefix); });
        if (minmax)
            (half ? counts.f16_minmax : counts.f32_minmax) += 1;
        else if (rounded)
            (half   ? counts.f16_arithmetic
             : wide ? counts.f64_arithmetic
                    : counts.f32_arithmetic) += 1;
        if (in.omod) (half ? counts.omod_f16 : counts.omod_f32) += 1;
        counts.clamp += in.clamp;
        if (!single) continue;
        for (const auto& operand : in.src)
            if (operand.kind == gpu::OperandKind::Literal && (in.literal & 0x7fffffffu) &&
                (in.literal & 0x7f800000u) == 0)
                ++counts.subnormal_literals;
    }
    return counts;
}

inline void print_float_mode(const gpu::RefusedShaderInputs& inputs,
                             const std::vector<uint32_t>& words) {
    bool available = false, flags = false, ieee = false;
    int dx10 = -1;   // -1: not recorded as 0, and this record cannot say that it was 1
    uint32_t mode = 0;
    if (!inputs.graphics) {
        const uint32_t rsrc1 = inputs.compute.compute_pgm_rsrc1;
        available = flags = rsrc1 != UINT32_MAX;
        if (available)
            mode = (rsrc1 >> 12) & 0xff, ieee = (rsrc1 >> 23) & 1, dx10 = (rsrc1 >> 21) & 1;
    } else if (inputs.stage == "ps") {
        const auto& c = inputs.graphics->invocation;
        available = c.float_mode.available, mode = c.float_mode.value;
        flags = c.float_flags.available, ieee = c.float_flags.ieee_mode;
        if (flags) dx10 = c.float_flags.dx10_clamp;
    } else {
        const auto& g = *inputs.graphics;
        const auto& m = g.selector == gpu::RefusedGraphicsCompiler::NggSubgroup
                            ? g.shell.float_mode
                            : g.vertex_float_mode;
        available = flags = m.available, mode = m.value, ieee = m.ieee_mode;
        if (m.clamp_passes_nan) dx10 = 0;
    }
    std::vector<uint32_t> program = words;
    if (inputs.graphics) {
        const auto& g = *inputs.graphics;
        program.assign(g.invocation.code.begin(), g.invocation.code.end());
        program.insert(program.end(), g.chain.begin(), g.chain.end());
    }
    const FloatModeCounts c = float_mode_counts(program);
    std::printf("float-mode stage=%s mode=%s%02x ieee=%s dx10-clamp=%s f32=%u f16=%u f64=%u "
                "minmax32=%u minmax16=%u cmp32=%u omod32=%u omod16=%u clamp=%u "
                "subnormal-literals=%u\n",
                inputs.stage.c_str(), available ? "0x" : "unknown:", mode,
                !flags ? "unknown"
                : ieee ? "1"
                       : "0",
                dx10 < 0 ? "not-recorded-as-0"
                : dx10   ? "1"
                         : "0",
                c.f32_arithmetic, c.f16_arithmetic, c.f64_arithmetic, c.f32_minmax, c.f16_minmax,
                c.f32_compare, c.omod_f32, c.omod_f16, c.clamp, c.subnormal_literals);
}

}   // namespace prosper::tools
