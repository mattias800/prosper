// Block-compressed textures sampled by compute shaders, uploaded as blocks.
//
// A BCn texture reaches the image as its detiled 4x4 blocks and the device decodes it while
// sampling. The CPU decoder it replaces expanded every texel to RGBA8, which cost over 100 ms for a
// 4096x4096 BC6H/BC7 atlas a title rewrites each frame, and clamped BC6H's HDR range to 0..1.
//
// Every shape, volumes too, takes this path except a cube lowered to six stacked faces (its faces need not start
// on a block row), a surface with a DCC fast clear (a block format cannot be cleared), and a device
// that cannot sample the format. Those keep the decoder. PROSPER_NO_COMPUTE_NATIVE_BC forces the
// decoder for a same-binary comparison.
//
// BC6H is native here although draws keep it clamped (native_bc_sampled_format, #4496): what a
// compute shader samples is an input to the title's own HDR arithmetic, not a colour this renderer
// shows in gamma space. CONFIDENCE: MED.
#pragma once

#include "diagnostics/env_cache.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <array>
#include <cstdlib>
#include <vulkan/vulkan.h>

namespace prosper::frontend {

inline VkFormat bc_vk_format(prosper::gpu::DataFormat format) {
    using prosper::gpu::DataFormat;
    switch (format) {
        case DataFormat::Bc1: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case DataFormat::Bc2: return VK_FORMAT_BC2_UNORM_BLOCK;
        case DataFormat::Bc3: return VK_FORMAT_BC3_UNORM_BLOCK;
        case DataFormat::Bc4: return VK_FORMAT_BC4_UNORM_BLOCK;
        case DataFormat::Bc5: return VK_FORMAT_BC5_UNORM_BLOCK;
        case DataFormat::Bc6: return VK_FORMAT_BC6H_UFLOAT_BLOCK;
        case DataFormat::Bc7: return VK_FORMAT_BC7_UNORM_BLOCK;
        case DataFormat::Bc4Snorm: return VK_FORMAT_BC4_SNORM_BLOCK;
        case DataFormat::Bc5Snorm: return VK_FORMAT_BC5_SNORM_BLOCK;
        case DataFormat::Bc6Signed: return VK_FORMAT_BC6H_SFLOAT_BLOCK;
        default: return VK_FORMAT_UNDEFINED;
    }
}

// Which BC formats one device samples. `feature_enabled` is textureCompressionBC as ENABLED at
// device creation, not as merely supported.
class ComputeBcFormats {
public:
    void probe(VkPhysicalDevice physical, bool feature_enabled) {
        flat_ = volume_ = {};
        if (!feature_enabled) return;
        constexpr VkFormatFeatureFlags required =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        for (size_t f = 0; f < flat_.size(); ++f) {
            const VkFormat format = bc_vk_format(static_cast<prosper::gpu::DataFormat>(f));
            if (format == VK_FORMAT_UNDEFINED) continue;
            VkFormatProperties properties{};
            vkGetPhysicalDeviceFormatProperties(physical, format, &properties);
            if ((properties.optimalTilingFeatures & required) != required) continue;
            flat_[f] = format;
            // Vulkan leaves a block-compressed 3D image to the device.
            VkImageFormatProperties limits{};
            if (vkGetPhysicalDeviceImageFormatProperties(
                    physical, format, VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_OPTIMAL,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0,
                    &limits) == VK_SUCCESS)
                volume_[f] = format;
        }
    }

    // The format a sampled binding uploads its blocks as, or UNDEFINED to keep the decoder.
    VkFormat sampled_format(const prosper::gpu::ShaderResource& resource, bool volume,
                            bool stacked_cube) const {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing sets it.
        if (PROSPER_ENV_ON("PROSPER_NO_COMPUTE_NATIVE_BC") || stacked_cube ||
            resource.compression_enabled || bc_vk_format(resource.format) == VK_FORMAT_UNDEFINED)
            return VK_FORMAT_UNDEFINED;
        return (volume ? volume_ : flat_)[static_cast<uint32_t>(resource.format)];
    }

private:
    using Formats =
        std::array<VkFormat, static_cast<uint32_t>(prosper::gpu::DataFormat::Last) + 1u>;
    Formats flat_{}, volume_{};
};

}   // namespace prosper::frontend
