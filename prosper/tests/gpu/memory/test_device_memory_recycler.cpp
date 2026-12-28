// Freed GPU-only memory is kept and handed out again (device_memory_recycler.hpp).
#include "gpu/memory/device_memory_recycler.hpp"

#include "gpu/diagnostics/gpu_memory_budget_vk.hpp"
#include "fixtures/render_runner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

namespace {

using prosper::gpu::DeviceMemoryRecycler;
using Handles = std::vector<uint64_t>;
constexpr uint32_t kKept = 0, kOther = 1, kNotKept = 2;

struct Recycler : ::testing::Test {
    DeviceMemoryRecycler recycler;
    void SetUp() override { recycler.enable((1u << kKept) | (1u << kOther), 1000); }
    void make_idle(uint64_t handle, uint32_t type, uint64_t bytes) {
        recycler.allocated(handle, type, bytes);
        EXPECT_EQ(recycler.release(handle), Handles{});
    }
};

}   // namespace

TEST_F(Recycler, HandsOutWhatWasFreed) {
    make_idle(7, kKept, 100);
    EXPECT_EQ(recycler.take(kKept, 100), 7u);
    EXPECT_EQ(recycler.take(kKept, 100), std::nullopt) << "it is in use";
    EXPECT_EQ(recycler.release(7), Handles{}) << "and can be kept again";
    EXPECT_EQ(recycler.take(kKept, 100), 7u);
    EXPECT_EQ(recycler.stats().reused, 2u);
}

TEST_F(Recycler, NeverHandsOutTooLittleAnotherTypeOrFarTooMuch) {
    make_idle(7, kKept, 100);
    EXPECT_EQ(recycler.take(kKept, 101), std::nullopt);
    EXPECT_EQ(recycler.take(kOther, 100), std::nullopt);
    EXPECT_EQ(recycler.take(kKept, 79), std::nullopt);
    EXPECT_EQ(recycler.take(kKept, 80), 7u);
}

TEST_F(Recycler, PicksTheSmallestThatFitsAndKeepsItsRealSize) {
    make_idle(1, kKept, 120);
    make_idle(2, kKept, 105);
    make_idle(3, kKept, 110);
    EXPECT_EQ(recycler.take(kKept, 100), 2u);
    EXPECT_EQ(recycler.stats().idle_bytes, 230u);
    EXPECT_EQ(recycler.release(2), Handles{});
    EXPECT_EQ(recycler.stats().idle_bytes, 335u) << "105 bytes, although 100 were asked for";
}

TEST_F(Recycler, GivesBackTheOldestWhenItIsFull) {
    make_idle(1, kKept, 400);
    make_idle(2, kOther, 400);
    recycler.allocated(3, kKept, 700);
    EXPECT_EQ(recycler.release(3), (Handles{1, 2}));
    recycler.allocated(4, kKept, 300);
    EXPECT_EQ(recycler.release(4), Handles{}) << "exactly full";
    recycler.allocated(5, kKept, 1001);
    EXPECT_EQ(recycler.release(5), Handles{5}) << "larger than everything that may be idle";
    EXPECT_EQ(recycler.stats().idle_bytes, 1000u);
}

TEST_F(Recycler, GivesBackWhatNobodyAskedForInAWhile) {
    const auto start = DeviceMemoryRecycler::Clock::now();
    const auto limit = DeviceMemoryRecycler::kLongestIdle;
    for (const uint64_t handle : {1u, 2u, 3u}) recycler.allocated(handle, kKept, 100);
    EXPECT_EQ(recycler.release(1, start), Handles{});
    EXPECT_EQ(recycler.release(2, start + limit), Handles{}) << "not longer than the limit";
    EXPECT_EQ(recycler.expired(start + limit), Handles{});
    EXPECT_EQ(recycler.release(3, start + limit + std::chrono::seconds{1}), Handles{1});
    EXPECT_EQ(recycler.expired(start + 3 * limit), (Handles{2, 3}));
    EXPECT_EQ(recycler.stats().idle_bytes, 0u);
}

TEST_F(Recycler, NeverHasManySmallBlocksIdle) {
    constexpr uint64_t kBlocks = DeviceMemoryRecycler::kMostBlocks;
    for (uint64_t handle = 1; handle <= kBlocks; ++handle) make_idle(handle, kKept, 1);
    recycler.allocated(kBlocks + 1, kKept, 1);
    EXPECT_EQ(recycler.release(kBlocks + 1), Handles{1});
    EXPECT_EQ(recycler.idle_bytes(1u << kKept), kBlocks);
    EXPECT_EQ(recycler.idle_bytes(1u << kOther), 0u);
}

TEST_F(Recycler, LeavesOtherMemoryAlone) {
    recycler.allocated(7, kNotKept, 100);
    EXPECT_EQ(recycler.release(7), Handles{7});
    EXPECT_EQ(recycler.release(8), Handles{8}) << "never seen, for example imported";
    EXPECT_EQ(recycler.take(kNotKept, 100), std::nullopt);
}

TEST_F(Recycler, GivesUpEverythingIdleWhenMemoryIsShort) {
    make_idle(1, kKept, 100);
    make_idle(2, kOther, 100);
    recycler.allocated(3, kKept, 100);
    Handles idle = recycler.drain();
    std::ranges::sort(idle);
    EXPECT_EQ(idle, (Handles{1, 2}));
    EXPECT_EQ(recycler.take(kKept, 100), std::nullopt);
    EXPECT_EQ(recycler.release(3), Handles{}) << "what is in use is not forgotten";
}

// The renderer's own device: the memory really comes back, and memory with a purpose of its own does not.
TEST(DeviceMemoryReuse, OnTheRenderersDevice) {
    const auto& ctx = prosper::test::render_vk_ctx();
    if (!ctx.ok) GTEST_SKIP() << "no Vulkan device";
    if (!prosper::gpu::recycles_memory_of(ctx.dev))
        GTEST_SKIP() << "all memory of this device can be mapped";
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(ctx.phys, &props);
    VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    info.allocationSize = 3u << 20u;
    while (props.memoryTypes[info.memoryTypeIndex].propertyFlags !=
           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        ++info.memoryTypeIndex;
    VkDeviceMemory first = VK_NULL_HANDLE, second = VK_NULL_HANDLE, other = VK_NULL_HANDLE;
    ASSERT_EQ(prosper::gpu::allocate_device_memory(ctx.dev, &info, &first), VK_SUCCESS);
    prosper::gpu::free_device_memory(ctx.dev, first);

    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    info.pNext = &flags;
    ASSERT_EQ(prosper::gpu::allocate_device_memory(ctx.dev, &info, &other), VK_SUCCESS);
    EXPECT_NE(other, first);
    info.pNext = nullptr;
    ASSERT_EQ(prosper::gpu::allocate_device_memory(ctx.dev, &info, &second), VK_SUCCESS);
    EXPECT_EQ(second, first);
    prosper::gpu::free_device_memory(ctx.dev, second);
    prosper::gpu::free_device_memory(ctx.dev, other);
}
