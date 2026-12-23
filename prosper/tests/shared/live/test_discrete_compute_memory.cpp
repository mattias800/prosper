// Which memory prosper's compute retile output and comparison flags use (#5613), over synthetic
// memory layouts. No device is created. Each expected index is read off the layout by hand.
#include "shared/live/discrete_compute_memory.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <vulkan/vulkan_core.h>

namespace {

using prosper::frontend::compare_flag_memory_type;
using prosper::frontend::host_memory_crosses_bus;
using prosper::frontend::host_read_memory_type;

constexpr VkMemoryPropertyFlags kNear = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
constexpr VkMemoryPropertyFlags kHost =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkMemoryPropertyFlags kCached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
constexpr uint32_t kAnyType = UINT32_MAX;

VkPhysicalDeviceMemoryProperties layout(std::initializer_list<VkMemoryPropertyFlags> types) {
    VkPhysicalDeviceMemoryProperties props{};
    for (const VkMemoryPropertyFlags flags : types)
        props.memoryTypes[props.memoryTypeCount++].propertyFlags = flags;
    return props;
}

// The RTX 4090 this was measured on.
const VkPhysicalDeviceMemoryProperties kNvidia =
    layout({0, kNear, kHost, kHost | kCached, kNear | kHost});

TEST(DiscreteComputeMemory, DiscreteGpuKeepsFlagsInDeviceMemory) {
    EXPECT_EQ(host_read_memory_type(kNvidia, kAnyType), 3u);
    EXPECT_TRUE(host_memory_crosses_bus(true, kNvidia, kAnyType));
    EXPECT_EQ(compare_flag_memory_type(true, kNvidia, kAnyType), 4u);
}

TEST(DiscreteComputeMemory, DiscreteGpuWithoutMappableDeviceMemoryStaysOnTheHost) {
    // Type 4 is excluded by the buffer's own mask, as on a card that exposes no such type.
    EXPECT_TRUE(host_memory_crosses_bus(true, kNvidia, 0b01111));
    EXPECT_EQ(compare_flag_memory_type(true, kNvidia, 0b01111), 2u);
}

TEST(DiscreteComputeMemory, IntegratedGpuKeepsOneHostBuffer) {
    // An APU can list host types without DEVICE_LOCAL; they are still the same physical memory.
    EXPECT_FALSE(host_memory_crosses_bus(false, kNvidia, kAnyType));
    EXPECT_EQ(compare_flag_memory_type(false, kNvidia, kAnyType), 3u);
}

TEST(DiscreteComputeMemory, SoftwareDeviceKeepsOneHostBuffer) {
    const auto software = layout({kNear | kHost | kCached});
    EXPECT_FALSE(host_memory_crosses_bus(true, software, kAnyType));
    EXPECT_EQ(compare_flag_memory_type(true, software, kAnyType), 0u);
}

TEST(DiscreteComputeMemory, NoUsableHostTypeIsNotACrossing) {
    const auto device_only = layout({kNear});
    EXPECT_FALSE(host_memory_crosses_bus(true, device_only, kAnyType));
    EXPECT_EQ(compare_flag_memory_type(true, device_only, kAnyType), UINT32_MAX);
}

}   // namespace
