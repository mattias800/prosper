// uniform_clear_texel.hpp -- one texel of a colour in a render target's own Vulkan format.
//
// A target whose DCC plane is one clear code is that colour everywhere. The renderer applies it as a
// clear value, and a CPU reader needs the bytes; both ask here, so a format the renderer keeps
// cannot be known to one and not to the other.
#pragma once

#include "gpu/resources/shader_resources.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace prosper::frontend {

struct ClearTexel {
    std::array<uint8_t, 16> bytes{};
    size_t size = 0;   // zero: a clear code names no colour in this format

    template <typename T>
    void append(T value) {
        std::memcpy(bytes.data() + size, &value, sizeof(value));
        size += sizeof(value);
    }
};

// Integer targets have no entry: a clear code means a normalized or float colour.
inline ClearTexel uniform_clear_texel(VkFormat format, const std::array<float, 4>& color) {
    const auto unorm = [&](uint32_t channel, float maximum) {
        return std::lround(std::clamp(color.at(channel), 0.0f, 1.0f) * maximum);
    };
    ClearTexel texel;
    const auto fill = [&](uint32_t channels, const auto& encode) {
        for (uint32_t channel = 0; channel < channels; ++channel) texel.append(encode(channel));
    };
    const auto unorm8 = [&](uint32_t c) { return static_cast<uint8_t>(unorm(c, 255.0f)); };
    const auto unorm16 = [&](uint32_t c) { return static_cast<uint16_t>(unorm(c, 65535.0f)); };
    const auto half = [&](uint32_t c) { return prosper::gpu::float_to_half(color.at(c)); };
    const auto full = [&](uint32_t c) { return color.at(c); };
    switch (format) {
        case VK_FORMAT_R8_UNORM: fill(1, unorm8); break;
        case VK_FORMAT_R8G8_UNORM: fill(2, unorm8); break;
        case VK_FORMAT_R8G8B8A8_UNORM: fill(4, unorm8); break;
        case VK_FORMAT_R16_UNORM: fill(1, unorm16); break;
        case VK_FORMAT_R16G16_UNORM: fill(2, unorm16); break;
        case VK_FORMAT_R16G16B16A16_UNORM: fill(4, unorm16); break;
        case VK_FORMAT_R16_SFLOAT: fill(1, half); break;
        case VK_FORMAT_R16G16_SFLOAT: fill(2, half); break;
        case VK_FORMAT_R16G16B16A16_SFLOAT: fill(4, half); break;
        case VK_FORMAT_R32_SFLOAT: fill(1, full); break;
        case VK_FORMAT_R32G32_SFLOAT: fill(2, full); break;
        case VK_FORMAT_R32G32B32A32_SFLOAT: fill(4, full); break;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            texel.append(static_cast<uint32_t>(unorm(0, 1023.0f)) |
                         (static_cast<uint32_t>(unorm(1, 1023.0f)) << 10) |
                         (static_cast<uint32_t>(unorm(2, 1023.0f)) << 20) |
                         (static_cast<uint32_t>(unorm(3, 3.0f)) << 30));
            break;
        case VK_FORMAT_B5G6R5_UNORM_PACK16:
            texel.append(static_cast<uint16_t>(static_cast<uint32_t>(unorm(0, 31.0f)) |
                                               (static_cast<uint32_t>(unorm(1, 63.0f)) << 5) |
                                               (static_cast<uint32_t>(unorm(2, 31.0f)) << 11)));
            break;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
            texel.append(static_cast<uint32_t>(prosper::gpu::float_to_f11(color[0])) |
                         (static_cast<uint32_t>(prosper::gpu::float_to_f11(color[1])) << 11) |
                         (static_cast<uint32_t>(prosper::gpu::float_to_f10(color[2])) << 22));
            break;
        default: break;
    }
    return texel;
}

}   // namespace prosper::frontend
