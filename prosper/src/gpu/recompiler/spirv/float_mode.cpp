// float_mode.cpp -- declares the launch FLOAT_MODE of the finished module (float_mode_support.hpp).
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/ir/lower/launch_float_mode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <set>
#include <utility>

namespace prosper::gpu {

void SpirvCompute::realize_float_mode() {
    const ir::LaunchFloatMode launch = ir::launch_float_mode(*this);
    const FloatModeRequest request{launch.mode_available, launch.mode, computes_in_f32(code, glsl),
                                   uses_half_floats, rounds_through_pack};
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
    float_mode_verdict = {launch.mode_available, launch.mode, std::move(plan.missing)};
}

} // namespace prosper::gpu
