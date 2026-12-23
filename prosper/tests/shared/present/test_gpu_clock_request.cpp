// What prosper asks an NVIDIA driver for, and when it may ask (#5642). No device is created: whether
// the driver then raises the clocks can only be measured on the card.
#include "shared/present/gpu_clock_request.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace {

using prosper::frontend::add_gpu_clock_request_extensions;
using prosper::frontend::GpuClockRequest;
using prosper::frontend::request_full_gpu_clocks;

std::vector<std::string> enabled_for(std::initializer_list<const char*> offered) {
    std::vector<VkExtensionProperties> available;
    for (const char* name : offered) {
        VkExtensionProperties extension{};
        std::snprintf(extension.extensionName, sizeof(extension.extensionName), "%s", name);
        available.push_back(extension);
    }
    std::vector<const char*> enabled{"VK_KHR_swapchain"};
    add_gpu_clock_request_extensions(available, enabled);
    return {enabled.begin(), enabled.end()};
}

TEST(GpuClockRequest, EnablesTheExtensionOnlyTogetherWithWhatItNeeds) {
    const std::vector<std::string> unchanged{"VK_KHR_swapchain"};
    EXPECT_EQ(enabled_for({"VK_KHR_present_id"}), unchanged);
    EXPECT_EQ(enabled_for({"VK_NV_low_latency2"}), unchanged) << "needs VK_KHR_present_id";
    EXPECT_EQ(enabled_for({"VK_NV_low_latency"}), unchanged) << "the older extension is another API";
    EXPECT_EQ(enabled_for({"VK_NV_low_latency2", "VK_KHR_present_id"}),
              (std::vector<std::string>{"VK_KHR_swapchain", "VK_KHR_present_id",
                                        "VK_NV_low_latency2"}));
}

VkLatencySleepModeInfoNV g_asked{};
VkResult g_answer = VK_SUCCESS;
VKAPI_ATTR VkResult VKAPI_CALL set_mode(VkDevice, VkSwapchainKHR,
                                        const VkLatencySleepModeInfoNV* mode) {
    g_asked = *mode;
    return g_answer;
}

TEST(GpuClockRequest, AsksForClocksWithoutPacingFrames) {
    g_answer = VK_SUCCESS;
    EXPECT_EQ(request_full_gpu_clocks(VK_NULL_HANDLE, VK_NULL_HANDLE, set_mode),
              GpuClockRequest::Requested);
    EXPECT_EQ(g_asked.sType, VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV);
    EXPECT_EQ(g_asked.lowLatencyBoost, VK_TRUE);
    EXPECT_EQ(g_asked.lowLatencyMode, VK_FALSE);
    EXPECT_EQ(g_asked.minimumIntervalUs, 0u);
}

TEST(GpuClockRequest, SaysWhenTheDriverCannotOrWillNot) {
    EXPECT_EQ(request_full_gpu_clocks(VK_NULL_HANDLE, VK_NULL_HANDLE, nullptr),
              GpuClockRequest::Unavailable);
    g_answer = VK_ERROR_INITIALIZATION_FAILED;
    EXPECT_EQ(request_full_gpu_clocks(VK_NULL_HANDLE, VK_NULL_HANDLE, set_mode),
              GpuClockRequest::Refused);
}

}   // namespace
