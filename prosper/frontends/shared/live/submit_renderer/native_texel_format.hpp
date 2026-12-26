// native_texel_format.hpp -- which sampled guest textures a draw uploads with the guest's own texels.
//
// Eight bits per channel hold neither light above 1.0 nor the steps of a 16-bit or 10-bit channel, and
// turning the texels into them costs a CPU pass over the whole surface.
#pragma once

#include "gpu/resources/shader_resources.hpp"
#include "shared/live/uniform_clear_texel.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace prosper::frontend::submit_renderer {

// The Vulkan format with the texels of `resource`, or VK_FORMAT_UNDEFINED for one that is decoded.
// A cube's half floats are widened to four channels, like those of an array.
inline VkFormat native_texel_format(const prosper::gpu::ShaderResource& resource) {
    using prosper::gpu::DataFormat;
    const bool is_cube = resource.img_dim == 3u;
    if (resource.cls != prosper::gpu::ResourceClass::Texture || resource.srgb ||
        !(resource.img_dim == 1u || resource.img_dim == 2u || resource.img_dim == 5u || is_cube))
        return VK_FORMAT_UNDEFINED;
    const uint32_t channels = resource.num_components;
    const auto pick = [channels](VkFormat one, VkFormat two, VkFormat four) {
        return channels == 1u   ? one
               : channels == 2u ? two
               : channels == 4u ? four
                                : VK_FORMAT_UNDEFINED;
    };
    switch (resource.format) {
        case DataFormat::Float16:
            return is_cube ? pick(VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                                  VK_FORMAT_R16G16B16A16_SFLOAT)
                           : pick(VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16G16_SFLOAT,
                                  VK_FORMAT_R16G16B16A16_SFLOAT);
        case DataFormat::
            Unorm8:   // four channels are RGBA8 anyway, and so is what a cube decodes to
            return is_cube ? VK_FORMAT_UNDEFINED
                           : pick(VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_UNDEFINED);
        case DataFormat::Unorm16:   // a cube of these is a depth cube, which has its own route
            return is_cube ? VK_FORMAT_UNDEFINED
                           : pick(VK_FORMAT_R16_UNORM, VK_FORMAT_R16G16_UNORM,
                                  VK_FORMAT_R16G16B16A16_UNORM);
        case DataFormat::Float10_11_11:
            return channels == 3u ? VK_FORMAT_B10G11R11_UFLOAT_PACK32 : VK_FORMAT_UNDEFINED;
        case DataFormat::Unorm2_10_10_10:
            return channels == 4u ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_UNDEFINED;
        default: return VK_FORMAT_UNDEFINED;
    }
}

inline uint32_t guest_texel_bytes(const prosper::gpu::ShaderResource& r) {
    const uint32_t packed = prosper::gpu::packed_image_texel_bytes(r.format);
    return packed ? packed
                  : prosper::gpu::data_format_bytes(r.format) *
                        (r.num_components ? r.num_components : 1u);
}

// Fills `texels` with the clear colour `rgba8`, whose channels are each 0 or 255.
inline void fill_cleared_native_texels(VkFormat format, const std::array<uint8_t, 4>& rgba8,
                                       std::vector<uint8_t>& texels) {
    std::array<float, 4> color{};
    std::ranges::transform(rgba8, color.begin(), [](uint8_t c) { return c ? 1.0f : 0.0f; });
    const ClearTexel texel = uniform_clear_texel(format, color);
    if (!texel.size) return;
    for (size_t at = 0; at + texel.size <= texels.size(); at += texel.size)
        std::memcpy(texels.data() + at, texel.bytes.data(), texel.size);
}

}   // namespace prosper::frontend::submit_renderer
