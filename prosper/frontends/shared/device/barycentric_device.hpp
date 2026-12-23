// VK_KHR_fragment_shader_barycentric for the rasterizing device: request before vkCreateDevice,
// publish to the recompiler after it succeeded (#5519). Without it, and under
// PROSPER_NO_FRAGMENT_BARYCENTRIC, a program that reads its I/J launch words stays refused.
#pragma once
#include "diagnostics/env_cache.hpp"
#include "gpu/recompiler/fragment_barycentrics.hpp"

#include <cstdio>
#include <cstring>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::frontend {

// The object must outlive vkCreateDevice: the create chain points here.
class BarycentricDevice {
public:
    void note_extension(const char* name) {
        advertised_ =
            advertised_ || !std::strcmp(name, VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    }
    void request(VkPhysicalDevice physical, VkDeviceCreateInfo& create,
                 std::vector<const char*>& extensions) {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): one cached read of a process-start setting
        if (!advertised_ || PROSPER_ENV_ON("PROSPER_NO_FRAGMENT_BARYCENTRIC")) return;
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.pNext = &features_;
        vkGetPhysicalDeviceFeatures2(physical, &features);
        enabled_ = features_.fragmentShaderBarycentric == VK_TRUE;
        if (!enabled_) return;
        features_.pNext = const_cast<void*>(create.pNext);
        create.pNext = &features_;
        extensions.push_back(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    }
    void publish(bool sample_rate_shading) const {
        const auto offered = !enabled_             ? gpu::PixelBarycentrics::Unavailable
                             : sample_rate_shading ? gpu::PixelBarycentrics::PerPixelAndSample
                                                   : gpu::PixelBarycentrics::PerPixel;
        gpu::publish_pixel_barycentrics(offered);
        std::fprintf(stderr, "[vk] fragment shader barycentrics %s\n",
                     enabled_ ? "ENABLED" : "unavailable");
    }

private:
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR features_{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    bool advertised_ = false, enabled_ = false;
};

}   // namespace prosper::frontend
