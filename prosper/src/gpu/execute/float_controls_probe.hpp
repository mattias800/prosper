// float_controls_probe.hpp — the Vulkan half of the SignedZeroInfNanPreserve contract (#3479/#3561).
//
// The contract itself — what the recompiler declares, why, and what the neutral state means — is in
// gpu/recompiler/rdna2_to_spirv.hpp beside publish_float_controls_support(). This header is only the
// part that has to speak Vulkan: ask a physical device whether it can execute a module declaring the
// mode, and publish that answer to the recompiler.
//
// It lives here, next to host_read_barrier.hpp, for the same reason that one does: the offscreen
// render backend (tests/fixtures/render_runner.h) and the live compute backend
// (frontends/shared/live/live_compute.cpp) both own Vulkan devices that execute the SAME recompiled
// modules, and two spellings of a device query is exactly how the two paths diverge. #3531's
// image-robustness helper was written after that had already happened once.
//
// A caller that gets this wrong FAILS SAFE. Publishing false (or never publishing) costs the Inf
// guarantee and emits a module every device can legally compile; the failure this guards against is
// the other direction — a module no device may legally compile, which drivers honour anyway and no
// test reports.
//
// ONE RESIDUAL LIMIT, stated rather than hidden: the verdict is process-global and read at emit
// time, so a module emitted before a device publishes gets the neutral answer. That direction is
// harmless — it loses the guarantee, never the legality. The harmful direction would need a
// publisher to RAISE the verdict after a module was emitted, and the AND is what makes that
// impossible: `supported` only ever goes true -> false. Publish at device creation, which is what
// both call sites do and what puts every publisher ahead of the first guest draw.
#pragma once

#include "gpu/recompiler/float64_support.hpp"
#include "gpu/recompiler/float32_rte_support.hpp"
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>

namespace prosper::gpu {

inline bool float32_rte_controls_compatible(const VkPhysicalDeviceFloatControlsProperties& p) {
    // Runtime SPIR-V 06291/06292: RTE32 alone needs independent 32-bit rounding settings.
    return p.shaderRoundingModeRTEFloat32 == VK_TRUE &&
           (p.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY ||
            p.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL);
}

// The device's answers in the form the FLOAT_MODE plan reads (float_mode_support.hpp).
inline uint32_t float_mode_support_bits(const VkPhysicalDeviceFloatControlsProperties& p) {
    uint32_t bits = 0;
    const auto add = [&](VkBool32 supported, uint32_t bit) {
        if (supported == VK_TRUE) bits |= bit;
    };
    add(p.shaderDenormFlushToZeroFloat16, kFloatFlush16);
    add(p.shaderDenormFlushToZeroFloat32, kFloatFlush32);
    add(p.shaderDenormFlushToZeroFloat64, kFloatFlush64);
    add(p.shaderDenormPreserveFloat16, kFloatPreserve16);
    add(p.shaderDenormPreserveFloat32, kFloatPreserve32);
    add(p.shaderDenormPreserveFloat64, kFloatPreserve64);
    add(p.shaderRoundingModeRTEFloat16, kFloatRte16);
    add(p.shaderRoundingModeRTEFloat32, kFloatRte32);
    add(p.shaderRoundingModeRTEFloat64, kFloatRte64);
    add(p.shaderRoundingModeRTZFloat16, kFloatRtz16);
    add(p.shaderRoundingModeRTZFloat32, kFloatRtz32);
    add(p.shaderRoundingModeRTZFloat64, kFloatRtz64);
    add(p.shaderSignedZeroInfNanPreserveFloat16, kFloatSpecials16);
    const auto independence = [&](VkShaderFloatControlsIndependence value, uint32_t only32,
                                  uint32_t all) {
        if (value == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL) bits |= only32 | all;
        if (value == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY) bits |= only32;
    };
    independence(p.denormBehaviorIndependence, kFloatDenorm32Independent,
                 kFloatDenormAllIndependent);
    independence(p.roundingModeIndependence, kFloatRound32Independent, kFloatRoundAllIndependent);
    return bits;
}

// Measure `physical` and publish the verdict. `instance_api_version` is the VkApplicationInfo
// apiVersion this device's instance was created with, and `float_controls_extension_enabled` is
// whether VK_KHR_shader_float_controls was ENABLED at vkCreateDevice (not merely advertised).
// `shader_float16_enabled` is likewise what vkCreateDevice ENABLED.
// Returns what was published: true only when a guest module may declare the mode on this device.
//
// Both halves of the Vulkan requirement are checked, because they fail independently:
//   -08742  the extension may be declared at all: effective API >= 1.2, or the extension enabled.
//   -08740  the device actually preserves signed zero / Inf / NaN for 32-bit float.
// The effective version is min(instance, physical device) — the same quantity the validation layer
// computes — so an instance that asked for 1.4 on a 1.1 physical device does not pass the first.
inline bool publish_device_float_controls(const char* owner, VkPhysicalDevice physical,
                                          uint32_t instance_api_version,
                                          bool float_controls_extension_enabled,
                                          bool shader_float16_enabled) {
    if (!physical) return false;
    VkPhysicalDeviceProperties base{};
    vkGetPhysicalDeviceProperties(physical, &base);
    const uint32_t effective = std::min(instance_api_version, base.apiVersion);
    const bool permitted =
        effective >= VK_API_VERSION_1_2 || float_controls_extension_enabled;

    bool preserve_float32 = false;
    bool rte32 = false, independent32 = false;
    uint32_t mode_bits = 0;
    if (permitted) {
        // Chain the struct only when the device can answer it. A pNext an implementation does not
        // recognize is skipped and leaves the struct as written — i.e. reads back as VK_FALSE — so
        // querying unconditionally would be safe but would also be indistinguishable from a genuine
        // "no", and the two have different diagnoses.
        VkPhysicalDeviceFloatControlsProperties float_controls{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
        VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties2.pNext = &float_controls;
        vkGetPhysicalDeviceProperties2(physical, &properties2);
        preserve_float32 = float_controls.shaderSignedZeroInfNanPreserveFloat32 == VK_TRUE;
        rte32 = float_controls.shaderRoundingModeRTEFloat32 == VK_TRUE;
        independent32 = float32_rte_controls_compatible(float_controls);
        mode_bits = float_mode_support_bits(float_controls);
    }
    if (shader_float16_enabled) mode_bits |= kFloatConvert16;

    publish_float_controls_support(preserve_float32, permitted);
    publish_float32_rte_support(rte32, independent32, permitted);
    publish_float_mode_support(mode_bits);
    const bool usable = preserve_float32 && permitted;
    // Both directions, as everywhere else in this family: a line that prints only on success makes
    // the failing case silent, and a silent failing case is how #3561's unmeasured claim survived a
    // full green test run. publish_float_controls_support() prints the diagnosis when the answer is
    // no; this line is the per-device record of what was asked and answered.
    std::fprintf(stderr,
                 "[%s] SignedZeroInfNanPreserve %s (api %u.%u, extension %s, "
                 "shaderSignedZeroInfNanPreserveFloat32 %s)\n",
                 owner, usable ? "ENABLED" : "unavailable",
                 VK_API_VERSION_MAJOR(effective), VK_API_VERSION_MINOR(effective),
                 float_controls_extension_enabled ? "enabled" : "not enabled",
                 permitted ? (preserve_float32 ? "VK_TRUE" : "VK_FALSE") : "not queryable");
    std::fprintf(stderr,
                 "[%s] guest FLOAT_MODE controls: flush32 %d preserve16 %d rte32 %d rte16 %d "
                 "shaderFloat16 %d (bits 0x%05x of 0x%05x)\n",
                 owner, (mode_bits & kFloatFlush32) != 0, (mode_bits & kFloatPreserve16) != 0,
                 (mode_bits & kFloatRte32) != 0, (mode_bits & kFloatRte16) != 0,
                 shader_float16_enabled, mode_bits, kFloatModeSupportAll);
    return usable;
}

// Property half of the binary64 verdict, also used by synthetic CPU tests and device fixtures.
inline bool float64_controls_compatible(const VkPhysicalDeviceFloatControlsProperties& properties) {
    // The module requests only DenormPreserve 64. Vulkan runtime SPIR-V rules 06289/06290
    // require matching modes at other widths on devices with restricted independence.
    return properties.shaderDenormPreserveFloat64 == VK_TRUE &&
           properties.shaderSignedZeroInfNanPreserveFloat64 == VK_TRUE &&
           properties.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
}

inline bool
publish_float64_device_support(bool shader_float64_enabled,
                               const VkPhysicalDeviceFloatControlsProperties& properties,
                               bool float_controls_permitted, bool shader_float_controls2_enabled) {
    const bool compatible_controls =
        shader_float_controls2_enabled && float64_controls_compatible(properties);
    publish_float64_support(shader_float64_enabled, compatible_controls, float_controls_permitted);
    return shader_float64_enabled && compatible_controls && float_controls_permitted;
}

// The binary64 half of the same measurement (float64_support.hpp, #5325). `shader_float64_enabled`
// is what vkCreateDevice ENABLED, never what the device advertises. Returns what was published.
inline bool publish_device_float64(const char* owner, VkPhysicalDevice physical,
                                   uint32_t instance_api_version, bool shader_float64_enabled,
                                   bool shader_float_controls2_enabled,
                                   bool float_controls_extension_enabled) {
    if (!physical) return false;
    VkPhysicalDeviceProperties base{};
    vkGetPhysicalDeviceProperties(physical, &base);
    const uint32_t effective = std::min(instance_api_version, base.apiVersion);
    const bool permitted = effective >= VK_API_VERSION_1_2 || float_controls_extension_enabled;
    VkPhysicalDeviceFloatControlsProperties float_controls{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    if (permitted) {
        VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties2.pNext = &float_controls;
        vkGetPhysicalDeviceProperties2(physical, &properties2);
    }
    const bool usable = publish_float64_device_support(shader_float64_enabled, float_controls,
                                                       permitted, shader_float_controls2_enabled);
    std::fprintf(
        stderr,
        "[%s] F64 %s (shaderFloat64 %s, shaderDenormPreserveFloat64 %s, "
        "shaderSignedZeroInfNanPreserveFloat64 %s, shaderFloatControls2 %s, "
        "denormBehaviorIndependence %u)\n",
        owner, usable ? "ENABLED" : "unavailable", shader_float64_enabled ? "enabled" : "off",
        permitted ? (float_controls.shaderDenormPreserveFloat64 == VK_TRUE ? "VK_TRUE" : "VK_FALSE")
                  : "not queryable",
        float_controls.shaderSignedZeroInfNanPreserveFloat64 == VK_TRUE ? "VK_TRUE" : "VK_FALSE",
        shader_float_controls2_enabled ? "enabled" : "off",
        static_cast<unsigned>(float_controls.denormBehaviorIndependence));
    return usable;
}

} // namespace prosper::gpu
