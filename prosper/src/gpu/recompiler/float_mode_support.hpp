// float_mode_support.hpp -- what the executing device can promise about denormals and rounding, and
// which SPIR-V execution modes realize one guest launch FLOAT_MODE there (#4059).
//
// AMD 70648 6.4, Table 24: FP_ROUND[1:0] and FP_DENORM[1:0] govern 32-bit operations, the upper
// halves of both fields 16- and 64-bit ones. SPV_KHR_float_controls names the same choices per
// width, and a device says for each whether it has it. A mode the device lacks is not declared: the
// program still runs with the host's own behaviour, and FloatModePlan::missing says so.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace prosper::gpu {

// The property bits of VkPhysicalDeviceFloatControlsProperties that this contract uses.
enum FloatModeSupportBit : uint32_t {
    kFloatFlush16 = 1u << 0,
    kFloatFlush32 = 1u << 1,
    kFloatFlush64 = 1u << 2,
    kFloatPreserve16 = 1u << 3,
    kFloatPreserve32 = 1u << 4,
    kFloatPreserve64 = 1u << 5,
    kFloatRte16 = 1u << 6,
    kFloatRte32 = 1u << 7,
    kFloatRte64 = 1u << 8,
    kFloatRtz16 = 1u << 9,
    kFloatRtz32 = 1u << 10,
    kFloatRtz64 = 1u << 11,
    // Independence INDEPENDENCE_ALL sets both bits of its pair, 32_BIT_ONLY the first one.
    kFloatDenorm32Independent = 1u << 12,
    kFloatDenormAllIndependent = 1u << 13,
    kFloatRound32Independent = 1u << 14,
    kFloatRoundAllIndependent = 1u << 15,
    kFloatConvert16 = 1u << 16,   // shaderFloat16 is ENABLED: OpFConvert may make a half
    kFloatSpecials16 = 1u << 17,   // shaderSignedZeroInfNanPreserveFloat16
};
inline constexpr uint32_t kFloatModeSupportAll = (1u << 18) - 1;

// Publish after device creation. Every device of the process executes the same modules, so the
// answers are ANDed. Nothing published means nothing may be declared.
void publish_float_mode_support(uint32_t bits);
uint32_t published_float_mode_support();
// The value the compile request carries, else the published one.
uint32_t requested_float_mode_support();
void reset_float_mode_support_for_test();

// SPIR-V 1.6 / SPV_KHR_float_controls. Each capability is its execution mode's number plus 5.
inline constexpr uint32_t kModeDenormPreserve = 4459, kModeDenormFlushToZero = 4460,
                          kModeRoundingRte = 4462, kModeRoundingRtz = 4463;
constexpr uint32_t float_mode_capability(uint32_t execution_mode) {
    return execution_mode + 5;
}

struct FloatModeRequest {
    bool available = false;   // the launch FLOAT_MODE is known
    uint8_t mode = 0;
    bool uses32 = false, uses16 = false;   // widths the module computes in
    // GLSL PackHalf2x16 rounds as the driver likes, whatever RoundingMode 16 says (RADV: to zero).
    bool rounds_through_pack = false;
    bool converts_to_half = false;   // OpFConvert, which follows the mode
    // PackHalf2x16 and UnpackHalf2x16 of a buffer, image or export FORMAT. FLOAT_MODE does not
    // govern those and they keep denormals, but an execution mode covers the whole module.
    bool converts_formats = false;
};
struct FloatModeDeclaration {
    uint32_t execution_mode = 0, width = 0;
    bool operator==(const FloatModeDeclaration&) const = default;
};
struct FloatModePlan {
    std::vector<FloatModeDeclaration> declarations;
    bool half_specials = false;   // declare SignedZeroInfNanPreserve 16
    // Comma-separated: what keeps the guest mode from being realized. Empty when it is, or when
    // the module computes in no float width. 64-bit work has its own contract (float64_support.hpp).
    std::string missing;
};
FloatModePlan plan_float_mode(const FloatModeRequest& request, uint32_t support);

// What became of one finished module's launch mode.
struct FloatModeVerdict {
    bool available = false;
    uint8_t mode = 0;
    std::string missing;   // FloatModePlan::missing
};
// Output-only port, implemented in gpu/diagnostics. A verdict with nothing missing is not reported.
void observe_float_mode(const char* stage, uint64_t program, const FloatModeVerdict& verdict);

// Whether the function words contain an operation that works in 32-bit floats.
bool computes_in_f32(std::span<const uint32_t> function_words, uint32_t glsl_set);

// Drops the denormal, rounding and 16-bit special-value modes a stored module declares and this
// device lacks, so a capture from another device stays a legal module. Returns how many it dropped.
size_t strip_unsupported_float_modes(std::vector<uint32_t>& spirv, uint32_t support);

// The device feature a stored module cannot run without, or nullptr. No declaration can be dropped
// for it: a module with half results contains 16-bit types.
const char* missing_float_feature(std::span<const uint32_t> spirv, uint32_t support);

}   // namespace prosper::gpu
