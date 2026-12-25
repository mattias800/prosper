// The one table of the colour formats the renderer hands to compute, frame captures and the replay
// tool as raw texels: the capture format it is stored as, the guest view that reads it one to one,
// its size and its log name. The Vulkan format is mapped in the frontend
// (shared/live/live_target_format.hpp), because this layer does not know Vulkan.
//
// Adding a format is one row here. The assertions below refuse a missing, repeated or misplaced one.
#pragma once
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace prosper::gpu {

struct ColorTargetFormat {
    LiveTargetPixelFormat live;
    GpuCaptureColorFormat captured;
    DataFormat view;
    uint32_t components;
    uint32_t bytes;
    const char* name;
};

inline constexpr std::array kColorTargetFormats = std::to_array<ColorTargetFormat>({
    {LiveTargetPixelFormat::Rgba8Unorm, GpuCaptureColorFormat::Rgba8Unorm, DataFormat::Unorm8, 4, 4,
     "rgba8"},
    {LiveTargetPixelFormat::Rgba16Float, GpuCaptureColorFormat::Rgba16Float, DataFormat::Float16, 4,
     8, "rgba16f"},
    {LiveTargetPixelFormat::R11G11B10Float, GpuCaptureColorFormat::R11G11B10Float,
     DataFormat::Float10_11_11, 3, 4, "r11g11b10f"},
    {LiveTargetPixelFormat::R8Unorm, GpuCaptureColorFormat::R8Unorm, DataFormat::Unorm8, 1, 1,
     "r8"},
    {LiveTargetPixelFormat::R32Uint, GpuCaptureColorFormat::R32Uint, DataFormat::Uint32, 1, 4,
     "r32ui"},
    {LiveTargetPixelFormat::R32Float, GpuCaptureColorFormat::R32Float, DataFormat::Float32, 1, 4,
     "r32f"},
    {LiveTargetPixelFormat::Rg8Unorm, GpuCaptureColorFormat::Rg8Unorm, DataFormat::Unorm8, 2, 2,
     "rg8"},
    {LiveTargetPixelFormat::Rgba32Float, GpuCaptureColorFormat::Rgba32Float, DataFormat::Float32, 4,
     16, "rgba32f"},
    {LiveTargetPixelFormat::Rg16Float, GpuCaptureColorFormat::Rg16Float, DataFormat::Float16, 2, 4,
     "rg16f"},
    {LiveTargetPixelFormat::R16Float, GpuCaptureColorFormat::R16Float, DataFormat::Float16, 1, 2,
     "r16f"},
    {LiveTargetPixelFormat::R8Uint, GpuCaptureColorFormat::R8Uint, DataFormat::Uint8, 1, 1, "r8ui"},
    {LiveTargetPixelFormat::Rg8Uint, GpuCaptureColorFormat::Rg8Uint, DataFormat::Uint8, 2, 2,
     "rg8ui"},
    {LiveTargetPixelFormat::Rgba8Uint, GpuCaptureColorFormat::Rgba8Uint, DataFormat::Uint8, 4, 4,
     "rgba8ui"},
    {LiveTargetPixelFormat::R16Uint, GpuCaptureColorFormat::R16Uint, DataFormat::Uint16, 1, 2,
     "r16ui"},
    {LiveTargetPixelFormat::Rg16Uint, GpuCaptureColorFormat::Rg16Uint, DataFormat::Uint16, 2, 4,
     "rg16ui"},
    {LiveTargetPixelFormat::Rgba16Uint, GpuCaptureColorFormat::Rgba16Uint, DataFormat::Uint16, 4, 8,
     "rgba16ui"},
    {LiveTargetPixelFormat::Rg32Uint, GpuCaptureColorFormat::Rg32Uint, DataFormat::Uint32, 2, 8,
     "rg32ui"},
    {LiveTargetPixelFormat::Rgba32Uint, GpuCaptureColorFormat::Rgba32Uint, DataFormat::Uint32, 4,
     16, "rgba32ui"},
    {LiveTargetPixelFormat::R8Sint, GpuCaptureColorFormat::R8Sint, DataFormat::Sint8, 1, 1, "r8i"},
    {LiveTargetPixelFormat::Rg8Sint, GpuCaptureColorFormat::Rg8Sint, DataFormat::Sint8, 2, 2,
     "rg8i"},
    {LiveTargetPixelFormat::Rgba8Sint, GpuCaptureColorFormat::Rgba8Sint, DataFormat::Sint8, 4, 4,
     "rgba8i"},
    {LiveTargetPixelFormat::R16Sint, GpuCaptureColorFormat::R16Sint, DataFormat::Sint16, 1, 2,
     "r16i"},
    {LiveTargetPixelFormat::Rg16Sint, GpuCaptureColorFormat::Rg16Sint, DataFormat::Sint16, 2, 4,
     "rg16i"},
    {LiveTargetPixelFormat::Rgba16Sint, GpuCaptureColorFormat::Rgba16Sint, DataFormat::Sint16, 4, 8,
     "rgba16i"},
    {LiveTargetPixelFormat::R32Sint, GpuCaptureColorFormat::R32Sint, DataFormat::Sint32, 1, 4,
     "r32i"},
    {LiveTargetPixelFormat::Rg32Sint, GpuCaptureColorFormat::Rg32Sint, DataFormat::Sint32, 2, 8,
     "rg32i"},
    {LiveTargetPixelFormat::Rgba32Sint, GpuCaptureColorFormat::Rgba32Sint, DataFormat::Sint32, 4,
     16, "rgba32i"},
    {LiveTargetPixelFormat::Rgb10a2Uint, GpuCaptureColorFormat::Rgb10a2Uint,
     DataFormat::Uint2_10_10_10, 4, 4, "rgb10a2ui"},
    {LiveTargetPixelFormat::R16Unorm, GpuCaptureColorFormat::R16Unorm, DataFormat::Unorm16, 1, 2,
     "r16"},
    {LiveTargetPixelFormat::Rg16Unorm, GpuCaptureColorFormat::Rg16Unorm, DataFormat::Unorm16, 2, 4,
     "rg16"},
    {LiveTargetPixelFormat::Rgba16Unorm, GpuCaptureColorFormat::Rgba16Unorm, DataFormat::Unorm16, 4,
     8, "rgba16"},
    {LiveTargetPixelFormat::Rg32Float, GpuCaptureColorFormat::Rg32Float, DataFormat::Float32, 2, 8,
     "rg32f"},
    {LiveTargetPixelFormat::Rgb10a2Unorm, GpuCaptureColorFormat::Rgb10a2Unorm,
     DataFormat::Unorm2_10_10_10, 4, 4, "rgb10a2"},
});

// The row of a format, or null for a value outside the enum.
constexpr const ColorTargetFormat* color_target_format(LiveTargetPixelFormat format) {
    const auto index = static_cast<size_t>(format);
    return index < kColorTargetFormats.size() ? &kColorTargetFormats[index] : nullptr;
}
constexpr const ColorTargetFormat* color_target_format(GpuCaptureColorFormat format) {
    const auto index = static_cast<size_t>(format);   // the serialized values start at 1
    return index && index <= kColorTargetFormats.size() ? &kColorTargetFormats[index - 1] : nullptr;
}

constexpr bool color_target_is_uint(const ColorTargetFormat& f) {
    return f.view == DataFormat::Uint8 || f.view == DataFormat::Uint16 ||
           f.view == DataFormat::Uint32 || f.view == DataFormat::Uint2_10_10_10;
}
constexpr bool color_target_is_sint(const ColorTargetFormat& f) {
    return f.view == DataFormat::Sint8 || f.view == DataFormat::Sint16 ||
           f.view == DataFormat::Sint32;
}
constexpr bool color_target_is_integer(const ColorTargetFormat& f) {
    return color_target_is_uint(f) || color_target_is_sint(f);
}

// The renderer holds the guest's own texel bytes, for a view of any format of the same size.
constexpr bool color_target_keeps_bytes(const ColorTargetFormat& f) {
    return color_target_is_integer(f) || f.view == DataFormat::Unorm16 ||
           f.view == DataFormat::Unorm2_10_10_10;
}

// One channel of an integer target's texel, zero-extended, with its width in bits.
struct ColorTargetChannel {
    uint32_t value;
    uint32_t bits;
};
inline ColorTargetChannel integer_target_channel(const ColorTargetFormat& f, const uint8_t* texel,
                                                 uint32_t channel) {
    uint32_t value = 0;
    if (f.view == DataFormat::Uint2_10_10_10 || f.view == DataFormat::Unorm2_10_10_10) {
        std::memcpy(&value, texel, sizeof(value));
        const uint32_t bits = channel == 3 ? 2u : 10u;
        return {(value >> (channel * 10)) & ((1u << bits) - 1u), bits};
    }
    const uint32_t width = f.bytes / f.components;
    std::memcpy(&value, texel + size_t{channel} * width, width);
    return {value, width * 8};
}

static_assert(kColorTargetFormats.size() == kLiveTargetPixelFormatCount &&
              kColorTargetFormats.size() == kGpuCaptureColorFormatCount);
static_assert(
    [] {
        for (size_t i = 0; i < kColorTargetFormats.size(); ++i)
            if (static_cast<size_t>(kColorTargetFormats[i].live) != i ||
                static_cast<size_t>(kColorTargetFormats[i].captured) != i + 1)
                return false;
        return true;
    }(),
    "rows are in enum order");

}   // namespace prosper::gpu
