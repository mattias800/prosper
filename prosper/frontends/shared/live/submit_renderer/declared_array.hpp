// The host texels of a guest 2D array that a draw samples as an array.
#pragma once
#include "gpu/resources/shader_resources.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::frontend::submit_renderer {

// Sixteen-bit channels keep their bits. A compressed surface decodes its clear codes to RGBA8.
inline VkFormat declared_array_format(const prosper::gpu::ShaderResource& resource) {
    using prosper::gpu::DataFormat;
    if (resource.format == DataFormat::Float32) return VK_FORMAT_R32G32B32A32_SFLOAT;
    if (resource.compression_enabled) return VK_FORMAT_R8G8B8A8_UNORM;
    switch (resource.format) {
        case DataFormat::Float16: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case DataFormat::Unorm16: return VK_FORMAT_R16G16B16A16_UNORM;
        case DataFormat::Unorm2_10_10_10: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        case DataFormat::Float10_11_11: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        default: return VK_FORMAT_R8G8B8A8_UNORM;
    }
}

inline uint32_t declared_array_texel_bytes(VkFormat format) {
    if (format == VK_FORMAT_R32G32B32A32_SFLOAT) return 16;
    return format == VK_FORMAT_R16G16B16A16_SFLOAT || format == VK_FORMAT_R16G16B16A16_UNORM ? 8
                                                                                             : 4;
}

// Texels of one to four channels as four. A missing channel reads 0, a missing alpha `one`. The bits
// of the others stay as they are, NaNs and signed zeros included.
template <typename Channel>
void expand_to_four(uint8_t* out, const std::vector<uint8_t>& texels, uint32_t channels,
                    Channel one) {
    const size_t bytes = size_t{channels} * sizeof(Channel);
    const std::array<Channel, 4> defaults{0, 0, 0, one};
    for (size_t at = 0; at + bytes <= texels.size(); at += bytes, out += sizeof(defaults)) {
        std::memcpy(out, defaults.data(), sizeof(defaults));
        std::memcpy(out, texels.data() + at, bytes);
    }
}
inline void expand_to_four_halves(uint8_t* out, const std::vector<uint8_t>& texels,
                                  uint32_t channels, bool is_float) {
    expand_to_four<uint16_t>(out, texels, channels, is_float ? 0x3c00 : 0xffff);
}
inline void expand_to_four_floats(uint8_t* out, const std::vector<uint8_t>& texels,
                                  uint32_t channels) {
    expand_to_four<uint32_t>(out, texels, channels, 0x3f800000u);
}

}   // namespace prosper::frontend::submit_renderer
