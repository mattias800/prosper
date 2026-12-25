// RGBA8 rendering of a captured render-target seed or live readback, for writing it as an image.
//
// This is the picture path. It clamps every channel to 0..1 and scales to 0..255, which is right
// for anything you LOOK at and wrong for anything you need the number of -- native_texels.hpp is
// the path for numbers. Both paths exist, and the picture path must cover every format the
// capture can carry: it used to handle five of the ten and return an empty vector for the rest,
// so `--output-target-after` armed successfully on an R32Float / Rgba32Float / Rg16Float /
// R16Float / Rg8Unorm target and then failed with "conversion unavailable ... actual=0" (#3765).
//
// THE SWITCH IS EXHAUSTIVE AND HAS NO `default`, deliberately. gpu_replay compiles with
// -Werror=switch, so a GpuCaptureColorFormat enumerator added later without a case here is a
// BUILD failure rather than another silent empty image. The trailing `return {}` after the switch
// is reachable only for an out-of-range value read from a capture file, never for a real member.
//
// Channel conventions, chosen to match what already existed rather than invented per format:
//   * one-channel formats replicate into gray (as R8Unorm and R32Uint always did);
//   * two-channel formats write R and G, with B = 0;
//   * formats with no alpha channel write A = 255; four-channel formats convert their own alpha,
//     as Rgba16Float always did.
#pragma once

#include "../../src/gpu/capture/color_target_formats.hpp"
#include "../../src/gpu/capture/gpu_capture.hpp"
#include "../../src/gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace prosper::gpu::replay_tool {

// Bytes per texel in a seed's `rgba` payload for each capture format. 0 = not a known member.
inline uint32_t rtt_seed_texel_bytes(prosper::gpu::GpuCaptureColorFormat format) {
    const auto* row = prosper::gpu::color_target_format(format);
    return row ? row->bytes : 0;
}

// A short name for log lines.
inline const char* rtt_seed_format_name(prosper::gpu::GpuCaptureColorFormat format) {
    const auto* row = prosper::gpu::color_target_format(format);
    return row ? row->name : "unknown";
}

// 0..1 float -> 0..255. EVERY non-finite value (NaN and both infinities) maps to 0, as do values
// <= 0; values >= 1 map to 255. That is exactly the rule the R11G11B10Float and Rgba16Float paths
// already used, kept byte-for-byte so no existing dump changes -- +inf reading as black is odd,
// and it is why native_texels.hpp exists for anything whose value matters.
inline uint8_t rtt_unit_to_byte(float value) {
    return !std::isfinite(value) || value <= 0.0f ? 0
         : value >= 1.0f ? 255
         : static_cast<uint8_t>(value * 255.0f + 0.5f);
}

// Integer texels as clamped channel values: one channel is grey, a missing blue is 0, a missing
// alpha is 255.
inline void write_integer_rgba8(const prosper::gpu::GpuCaptureRttSeed& seed,
                                const prosper::gpu::ColorTargetFormat& format,
                                std::vector<uint8_t>& rgba) {
    for (size_t texel = 0; texel * 4 < rgba.size(); ++texel) {
        uint8_t* out = &rgba[texel * 4];
        out[3] = 255;
        for (uint32_t channel = 0; channel < format.components; ++channel) {
            const auto [value, bits] = prosper::gpu::integer_target_channel(
                format, seed.rgba.data() + texel * format.bytes, channel);
            const bool negative =
                prosper::gpu::color_target_is_sint(format) && (value >> (bits - 1)) != 0;
            out[channel] = negative ? 0 : static_cast<uint8_t>(std::min(value, 255u));
        }
        if (format.components == 1) out[1] = out[2] = out[0];
    }
}

// The seed's texels as tightly packed RGBA8, or an empty vector when the payload size does not
// match its extent and format (or the format is not a known member).
inline std::vector<uint8_t> rtt_seed_to_rgba8(const prosper::gpu::GpuCaptureRttSeed& seed) {
    using F = prosper::gpu::GpuCaptureColorFormat;
    const size_t texels = static_cast<size_t>(seed.width) * seed.height;
    const uint32_t bytes = rtt_seed_texel_bytes(seed.format);
    if (!bytes || seed.rgba.size() != texels * bytes) return {};
    const uint8_t* src = seed.rgba.data();
    std::vector<uint8_t> rgba(texels * 4, 0);

    auto half_at = [&](size_t texel, uint32_t channel) {
        uint16_t half = 0;
        std::memcpy(&half, src + texel * bytes + channel * 2, sizeof(half));
        return prosper::gpu::half_to_float(half);
    };
    auto f32_at = [&](size_t texel, uint32_t channel) {
        float value = 0.0f;
        std::memcpy(&value, src + texel * bytes + channel * 4, sizeof(value));
        return value;
    };
    auto gray = [&](size_t texel, uint8_t value) {
        rgba[texel * 4] = rgba[texel * 4 + 1] = rgba[texel * 4 + 2] = value;
        rgba[texel * 4 + 3] = 255;
    };

    switch (seed.format) {
        case F::Rgba8Unorm:
            return seed.rgba;
        case F::R11G11B10Float:
            for (size_t texel = 0; texel < texels; ++texel) {
                uint32_t packed = 0;
                std::memcpy(&packed, src + texel * 4, sizeof(packed));
                rgba[texel * 4] = rtt_unit_to_byte(
                    prosper::gpu::f11_to_float(static_cast<uint16_t>(packed)));
                rgba[texel * 4 + 1] = rtt_unit_to_byte(
                    prosper::gpu::f11_to_float(static_cast<uint16_t>(packed >> 11)));
                rgba[texel * 4 + 2] = rtt_unit_to_byte(
                    prosper::gpu::f10_to_float(static_cast<uint16_t>(packed >> 22)));
                rgba[texel * 4 + 3] = 255;
            }
            return rgba;
        case F::R8Unorm:
            for (size_t texel = 0; texel < texels; ++texel) gray(texel, src[texel]);
            return rgba;
        // Integers have no 0..1 range. Each channel is clamped to 0..255, so a small id or a mask
        // stays readable and a negative value is black.
        case F::R32Uint:
        case F::R8Uint:
        case F::Rg8Uint:
        case F::Rgba8Uint:
        case F::R16Uint:
        case F::Rg16Uint:
        case F::Rgba16Uint:
        case F::Rg32Uint:
        case F::Rgba32Uint:
        case F::R8Sint:
        case F::Rg8Sint:
        case F::Rgba8Sint:
        case F::R16Sint:
        case F::Rg16Sint:
        case F::Rgba16Sint:
        case F::R32Sint:
        case F::Rg32Sint:
        case F::Rgba32Sint:
        case F::Rgb10a2Uint:
            write_integer_rgba8(seed, *prosper::gpu::color_target_format(seed.format), rgba);
            return rgba;
        case F::Rgb10a2Unorm:
            for (size_t texel = 0; texel < texels; ++texel)
                for (uint32_t channel = 0; channel < 4; ++channel) {
                    const auto [value, bits] = prosper::gpu::integer_target_channel(
                        *prosper::gpu::color_target_format(seed.format), src + texel * 4, channel);
                    const uint32_t maximum = (1u << bits) - 1u;
                    rgba[texel * 4 + channel] =
                        static_cast<uint8_t>((value * 255u + maximum / 2u) / maximum);
                }
            return rgba;
        case F::R16Unorm:
        case F::Rg16Unorm:
        case F::Rgba16Unorm: {
            const uint32_t channels = bytes / 2;
            for (size_t texel = 0; texel < texels; ++texel) {
                rgba[texel * 4 + 3] = 255;
                for (uint32_t channel = 0; channel < channels; ++channel) {
                    uint16_t value = 0;
                    std::memcpy(&value, src + texel * bytes + size_t{channel} * 2, sizeof(value));
                    rgba[texel * 4 + channel] = prosper::gpu::unorm16_to_unorm8(value);
                }
                if (channels == 1) gray(texel, rgba[texel * 4]);
            }
            return rgba;
        }
        case F::Rgba16Float:
            for (size_t texel = 0; texel < texels; ++texel)
                for (uint32_t channel = 0; channel < 4; ++channel)
                    rgba[texel * 4 + channel] = rtt_unit_to_byte(half_at(texel, channel));
            return rgba;
        case F::R32Float:
            for (size_t texel = 0; texel < texels; ++texel)
                gray(texel, rtt_unit_to_byte(f32_at(texel, 0)));
            return rgba;
        case F::Rgba32Float:
            for (size_t texel = 0; texel < texels; ++texel)
                for (uint32_t channel = 0; channel < 4; ++channel)
                    rgba[texel * 4 + channel] = rtt_unit_to_byte(f32_at(texel, channel));
            return rgba;
        case F::Rg32Float:
            for (size_t texel = 0; texel < texels; ++texel) {
                rgba[texel * 4] = rtt_unit_to_byte(f32_at(texel, 0));
                rgba[texel * 4 + 1] = rtt_unit_to_byte(f32_at(texel, 1));
                rgba[texel * 4 + 3] = 255;
            }
            return rgba;
        case F::Rg16Float:
            for (size_t texel = 0; texel < texels; ++texel) {
                rgba[texel * 4] = rtt_unit_to_byte(half_at(texel, 0));
                rgba[texel * 4 + 1] = rtt_unit_to_byte(half_at(texel, 1));
                rgba[texel * 4 + 3] = 255;
            }
            return rgba;
        case F::R16Float:
            for (size_t texel = 0; texel < texels; ++texel)
                gray(texel, rtt_unit_to_byte(half_at(texel, 0)));
            return rgba;
        case F::Rg8Unorm:
            for (size_t texel = 0; texel < texels; ++texel) {
                rgba[texel * 4] = src[texel * 2];
                rgba[texel * 4 + 1] = src[texel * 2 + 1];
                rgba[texel * 4 + 3] = 255;
            }
            return rgba;
    }
    return {};
}

}  // namespace prosper::gpu::replay_tool
