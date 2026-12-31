// The Vulkan format of a guest storage image that a program reads and writes as itself.
#pragma once
#include "gpu/resources/shader_resources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>

namespace prosper::frontend {
inline VkFormat native_storage_vk_format(prosper::gpu::DataFormat format, uint32_t components) {
    using prosper::gpu::DataFormat;
    switch (format) {
        case DataFormat::Unorm8:
            if (components == 1) return VK_FORMAT_R8_UNORM;
            if (components == 2) return VK_FORMAT_R8G8_UNORM;
            if (components == 4) return VK_FORMAT_R8G8B8A8_UNORM;
            break;
        case DataFormat::Unorm16:
            if (components == 1) return VK_FORMAT_R16_UNORM;
            if (components == 2) return VK_FORMAT_R16G16_UNORM;
            if (components == 4) return VK_FORMAT_R16G16B16A16_UNORM;
            break;
        case DataFormat::Float16:
            if (components == 1) return VK_FORMAT_R16_SFLOAT;
            if (components == 2) return VK_FORMAT_R16G16_SFLOAT;
            if (components == 4) return VK_FORMAT_R16G16B16A16_SFLOAT;
            break;
        case DataFormat::Float32:
            if (components == 1) return VK_FORMAT_R32_SFLOAT;
            if (components == 2) return VK_FORMAT_R32G32_SFLOAT;
            if (components == 4) return VK_FORMAT_R32G32B32A32_SFLOAT;
            break;
        case DataFormat::Float10_11_11:
            if (components == 3) return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
            break;
        case DataFormat::Unorm2_10_10_10:
            if (components == 4) return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
            break;
        case DataFormat::Uint2_10_10_10:
            if (components == 4) return VK_FORMAT_A2B10G10R10_UINT_PACK32;
            break;
        case DataFormat::Uint32:
            if (components == 1) return VK_FORMAT_R32_UINT;
            if (components == 2) return VK_FORMAT_R32G32_UINT;
            if (components == 4) return VK_FORMAT_R32G32B32A32_UINT;
            break;
        case DataFormat::Uint16:
            if (components == 1) return VK_FORMAT_R16_UINT;
            if (components == 2) return VK_FORMAT_R16G16_UINT;
            if (components == 4) return VK_FORMAT_R16G16B16A16_UINT;
            break;
        case DataFormat::Uint8:
            if (components == 1) return VK_FORMAT_R8_UINT;
            if (components == 2) return VK_FORMAT_R8G8_UINT;
            if (components == 4) return VK_FORMAT_R8G8B8A8_UINT;
            break;
        default: break;
    }
    return VK_FORMAT_UNDEFINED;
}
}   // namespace prosper::frontend
