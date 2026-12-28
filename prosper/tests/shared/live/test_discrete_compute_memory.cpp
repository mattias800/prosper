// Which memory prosper's compute retile output and result comparison use (#5613), over synthetic
// memory layouts. No device is created. Each expected index is read off the layout by hand.
#include "shared/live/discrete_compute_memory.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace {

using prosper::frontend::allocate_compare_memory;
using prosper::frontend::compare_memory_type;
using prosper::frontend::DeviceMemoryBackoff;
using prosper::frontend::host_memory_crosses_bus;
using prosper::frontend::host_read_memory_type;
using prosper::frontend::retile_output_memory_type;

constexpr VkMemoryPropertyFlags kNear = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
constexpr VkMemoryPropertyFlags kHost =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkMemoryPropertyFlags kCached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
constexpr uint32_t kAnyType = UINT32_MAX;

constexpr VkPhysicalDeviceMemoryProperties
layout(std::initializer_list<VkMemoryPropertyFlags> types) {
    VkPhysicalDeviceMemoryProperties props{};
    props.memoryHeapCount = 1;
    props.memoryHeaps[0].size = 24ull << 30;
    for (const VkMemoryPropertyFlags flags : types)
        props.memoryTypes[props.memoryTypeCount++].propertyFlags = flags;
    return props;
}

// The RTX 4090 this was measured on.
constexpr VkPhysicalDeviceMemoryProperties kNvidia =
    layout({0, kNear, kHost, kHost | kCached, kNear | kHost});

TEST(DiscreteComputeMemory, DiscreteGpuKeepsComparisonsInDeviceMemory) {
    EXPECT_EQ(host_read_memory_type(kNvidia, kAnyType), 3u);
    EXPECT_TRUE(host_memory_crosses_bus(true, kNvidia, kAnyType));
    EXPECT_EQ(compare_memory_type(true, kNvidia, {256, 256, kAnyType}), 4u);
}

TEST(DiscreteComputeMemory, DiscreteGpuWithoutMappableDeviceMemoryStaysOnTheHost) {
    // Type 4 is excluded by the buffer's own mask, as on a card that exposes no such type.
    EXPECT_TRUE(host_memory_crosses_bus(true, kNvidia, 0b01111));
    EXPECT_EQ(compare_memory_type(true, kNvidia, {256, 256, 0b01111}), 3u);
}

TEST(DiscreteComputeMemory, ASmallMappableWindowTakesOnlySmallComparisonBuffers) {
    // Without resizable BAR the mappable device memory is its own 256 MiB heap.
    auto window = kNvidia;
    window.memoryHeapCount = 2;
    window.memoryHeaps[1].size = 256ull << 20;
    window.memoryTypes[4].heapIndex = 1;
    EXPECT_EQ(compare_memory_type(true, window, {4ull << 20, 256, kAnyType}), 4u);
    EXPECT_EQ(compare_memory_type(true, window, {(4ull << 20) + 256, 256, kAnyType}), 3u);
    EXPECT_EQ(compare_memory_type(true, kNvidia, {128ull << 20, 256, kAnyType}), 4u);
}

TEST(DiscreteComputeMemory, RetileOutputNeverSharesATypeWithMappedUploads) {
    EXPECT_EQ(retile_output_memory_type(kNvidia, kAnyType), 1u);
    EXPECT_EQ(retile_output_memory_type(kNvidia, 0b11101), UINT32_MAX);  // only type 4 is near
    EXPECT_EQ(retile_output_memory_type(kNvidia, 0b01100), UINT32_MAX);   // no device memory at all
}

TEST(DiscreteComputeMemory, TheReserveForReuseGrowsWithADiscreteCard) {
    using prosper::frontend::compute_memory_pool_default_mib;
    auto card = kNvidia;
    const auto reserve = [&card](uint64_t gib, bool discrete = true) {
        card.memoryHeapCount = 2;
        card.memoryHeaps[0] = {gib << 30, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
        card.memoryHeaps[1] = {64ull << 30, 0};   // the PC's own memory does not count
        return compute_memory_pool_default_mib(discrete, card);
    };
    EXPECT_EQ(reserve(4), 640u);
    EXPECT_EQ(reserve(8), 1024u);
    EXPECT_EQ(reserve(24), 3072u);
    EXPECT_EQ(reserve(48), 3072u);
    EXPECT_EQ(reserve(24, false), 640u);
    // A software device's only memory is near and mappable at once.
    EXPECT_EQ(compute_memory_pool_default_mib(true, layout({kNear | kHost | kCached})), 640u);
}

TEST(DiscreteComputeMemory, IntegratedGpuKeepsOneHostBuffer) {
    // An APU can list host types without DEVICE_LOCAL; they are still the same physical memory.
    EXPECT_FALSE(host_memory_crosses_bus(false, kNvidia, kAnyType));
    EXPECT_EQ(compare_memory_type(false, kNvidia, {256, 256, kAnyType}), 3u);
}

TEST(DiscreteComputeMemory, SoftwareDeviceKeepsOneHostBuffer) {
    const auto software = layout({kNear | kHost | kCached});
    EXPECT_FALSE(host_memory_crosses_bus(true, software, kAnyType));
    EXPECT_EQ(compare_memory_type(true, software, {256, 256, kAnyType}), 0u);
}

TEST(DiscreteComputeMemory, NoUsableHostTypeIsNotACrossing) {
    const auto device_only = layout({kNear});
    EXPECT_FALSE(host_memory_crosses_bus(true, device_only, kAnyType));
    EXPECT_EQ(compare_memory_type(true, device_only, {256, 256, kAnyType}), UINT32_MAX);
}

// Records the memory types asked for and refuses the device's own, as a full card does.
struct FullCard {
    VkPhysicalDeviceMemoryProperties memory = kNvidia;
    DeviceMemoryBackoff device_memory_backoff;
    std::vector<uint32_t> asked;
    int allocation = 0;
    VkDeviceMemory allocate_memory(VkDeviceSize, uint32_t type, bool) {
        asked.push_back(type);
        return type == 4 ? VK_NULL_HANDLE : reinterpret_cast<VkDeviceMemory>(&allocation);
    }
};

TEST(DiscreteComputeMemory, FlagsFallBackToTheHostAndStopAskingAFullCard) {
    FullCard card;
    const VkMemoryRequirements requirements{256, 256, kAnyType};
    EXPECT_NE(allocate_compare_memory(card, true, requirements), VK_NULL_HANDLE);
    EXPECT_EQ(card.asked, (std::vector<uint32_t>{4, 3}));
    card.asked.clear();
    for (uint32_t i = 0; i < DeviceMemoryBackoff::kSkippedRequests; ++i)
        EXPECT_NE(allocate_compare_memory(card, true, requirements), VK_NULL_HANDLE);
    EXPECT_EQ(card.asked, std::vector<uint32_t>(DeviceMemoryBackoff::kSkippedRequests, 3));
    card.asked.clear();
    EXPECT_NE(allocate_compare_memory(card, true, requirements), VK_NULL_HANDLE);
    EXPECT_EQ(card.asked, (std::vector<uint32_t>{4, 3})) << "asks again once the wait is over";
}

}   // namespace
