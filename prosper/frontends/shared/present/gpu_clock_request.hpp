#pragma once
// Asks an NVIDIA driver to run the card at full speed while a game is on screen (#5642).
//
// prosper submits a little GPU work and waits for it, many times per frame. The card idles between the
// pieces, so the driver sees a light load and keeps it in a power-saving state: core, memory and the
// PCIe link at a fraction of their speed, while the frame is waiting for exactly that hardware.
//
// VK_NV_low_latency2 is how a Vulkan application says so. Only its boost hint is used. Low-latency
// mode stays off, so nothing here paces or delays a frame. Other vendors do not offer the extension.
//
// PROSPER_NO_GPU_CLOCK_REQUEST leaves device and swapchain as they were without this file, for an A/B
// or to save power.
#include "diagnostics/env_cache.hpp"

#include <cstring>
#include <span>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::frontend {

inline bool gpu_clock_request_disabled() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one cached read; nothing writes the environment.
    return PROSPER_ENV_ON("PROSPER_NO_GPU_CLOCK_REQUEST");
}

// Adds what the request needs to a device about to be created, or nothing: VK_NV_low_latency2 may
// only be enabled together with VK_KHR_present_id.
inline void add_gpu_clock_request_extensions(std::span<const VkExtensionProperties> available,
                                             std::vector<const char*>& enabled) {
    if (gpu_clock_request_disabled()) return;
    const auto offers = [&](const char* name) {
        for (const VkExtensionProperties& extension : available)
            if (!std::strcmp(extension.extensionName, name)) return true;
        return false;
    };
    if (!offers(VK_NV_LOW_LATENCY_2_EXTENSION_NAME) || !offers(VK_KHR_PRESENT_ID_EXTENSION_NAME))
        return;
    enabled.push_back(VK_KHR_PRESENT_ID_EXTENSION_NAME);
    enabled.push_back(VK_NV_LOW_LATENCY_2_EXTENSION_NAME);
}

enum class GpuClockRequest { Unavailable, Refused, Requested };

// `set_mode` is the device's vkSetLatencySleepModeNV, null when the extension is not enabled.
inline GpuClockRequest request_full_gpu_clocks(VkDevice device, VkSwapchainKHR swapchain,
                                               PFN_vkSetLatencySleepModeNV set_mode) {
    if (!set_mode) return GpuClockRequest::Unavailable;
    VkLatencySleepModeInfoNV mode{VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV};
    mode.lowLatencyMode = VK_FALSE;
    mode.lowLatencyBoost = VK_TRUE;
    return set_mode(device, swapchain, &mode) == VK_SUCCESS ? GpuClockRequest::Requested
                                                            : GpuClockRequest::Refused;
}

// The request belongs to the swapchain, so repeat it for every new one.
inline GpuClockRequest request_full_gpu_clocks(VkDevice device, VkSwapchainKHR swapchain) {
    return request_full_gpu_clocks(device, swapchain,
                                   reinterpret_cast<PFN_vkSetLatencySleepModeNV>(
                                       vkGetDeviceProcAddr(device, "vkSetLatencySleepModeNV")));
}

}   // namespace prosper::frontend
