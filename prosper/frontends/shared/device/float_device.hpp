// The float features one executing device enables, and what it then publishes to the recompiler.
// Every device owner that runs recompiled guest modules uses this, so the two answers are measured
// the same way (#3479, #5325, #4059).
#pragma once
#include "shared/device/float_transport.hpp"
#include "gpu/execute/float_controls_probe.hpp"
#include "gpu/recompiler/float_mode_support.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace prosper::frontend {

// `request` before vkCreateDevice, and the object must outlive it: the create chain points here.
// `publish` only after it succeeded: publishers are ANDed, so a device that never came up would
// veto the others. shaderFloat16 lets a half result round as the guest's FLOAT_MODE says.
struct FloatDeviceFeatures {
    VkPhysicalDeviceShaderFloatControls2Features controls2{};
    VkPhysicalDeviceShaderFloat16Int8Features float16{};
    gpu::FloatTransportConfig transport{};

    gpu::FloatTransportConfig request(const char* owner, VkPhysicalDevice physical,
                                      uint32_t instance_api, VkDeviceCreateInfo& create) {
        transport = acquire_float_transport_device_features(owner, physical, instance_api,
                                                            controls2, create);
        float16 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.pNext = &float16;
        vkGetPhysicalDeviceFeatures2(physical, &features);
        float16.shaderInt8 = VK_FALSE;
        if (float16.shaderFloat16) {
            float16.pNext = const_cast<void*>(create.pNext);
            create.pNext = &float16;
        }
        return transport;
    }
    void publish(const char* owner, VkPhysicalDevice physical, uint32_t instance_api,
                 bool float64_enabled) const {
        // Core from Vulkan 1.2, so no extension is requested.
        constexpr bool kExtensionEnabled = false;
        gpu::publish_device_float_controls(owner, physical, instance_api, kExtensionEnabled,
                                           float16.shaderFloat16 == VK_TRUE);
        gpu::publish_device_float64(owner, physical, instance_api, float64_enabled,
                                    controls2.shaderFloatControls2 == VK_TRUE, kExtensionEnabled);
        gpu::publish_float_transport_config(transport);
    }
};

// vkCreateShaderModule's input without the FLOAT_MODE declarations this device lacks: a module
// from another device's capture may carry them. A module that needs Float16 is not helped by this.
class FloatModeAdmittedModule {
public:
    explicit FloatModeAdmittedModule(const VkShaderModuleCreateInfo& module) : info_(module) {
        const std::span words(module.pCode, module.codeSize / sizeof(uint32_t));
        words_.assign(words.begin(), words.end());
        if (!gpu::strip_unsupported_float_modes(words_, gpu::published_float_mode_support()))
            return;
        info_.pCode = words_.data();
        info_.codeSize = std::span(words_).size_bytes();
    }
    FloatModeAdmittedModule(const FloatModeAdmittedModule&) = delete;
    FloatModeAdmittedModule& operator=(const FloatModeAdmittedModule&) = delete;
    const VkShaderModuleCreateInfo* info() const { return &info_; }

private:
    VkShaderModuleCreateInfo info_;
    std::vector<uint32_t> words_;
};

} // namespace prosper::frontend
