// A full pool gives up the sizes it has not used for longest, never the ones in use.
#include "../../fixtures/render_runner.h"
#include "gpu/memory/memory_pool_recency.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <unordered_map>
#include <vector>

namespace {

using Pool = std::unordered_map<int, std::vector<int>>;

TEST(MemoryPoolRecency, TheOldestSizeGoesFirst) {
    prosper::gpu::MemoryPoolRecency<int, std::hash<int>> recency;
    Pool idle{{10, {1, 2}}, {20, {3}}, {30, {4}}};
    recency.touch(10);
    recency.touch(20);
    recency.touch(30);
    recency.touch(10);
    int free = 0;
    std::vector<int> evicted;
    const auto evict = [&](int size, int id) {
        free += size;
        evicted.push_back(id);
    };
    recency.touch(40);
    EXPECT_TRUE(recency.make_room(idle, 40, [&] { return free >= 45; }, evict));
    EXPECT_EQ(evicted, (std::vector<int>{3, 4}));
    EXPECT_EQ(idle.size(), 1u);
}

TEST(MemoryPoolRecency, TheIncomingSizeIsNotTradedForItself) {
    prosper::gpu::MemoryPoolRecency<int, std::hash<int>> recency;
    Pool idle{{10, {1}}};
    recency.touch(10);
    EXPECT_FALSE(recency.make_room(idle, 10, [] { return false; }, [](int, int) { FAIL(); }));
    EXPECT_EQ(idle.at(10).size(), 1u);
}

TEST(MemoryPoolRecency, ASizeInUseIsReusedAfterThePoolFilledWithOthers) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): before the pool reads it, in the only thread
    ASSERT_EQ(setenv("PROSPER_MEMORY_POOL_MB", "8", 1), 0);
    const auto& ctx = prosper::test::render_vk_ctx();
    if (!ctx.ok) GTEST_SKIP() << "no Vulkan device";
    constexpr VkDeviceSize kMiB = 1u << 20;
    std::vector<VkDeviceMemory> old;
    old.reserve(8);
    for (int i = 0; i < 8; ++i)
        old.push_back(prosper::test::allocate_transient_render_memory(ctx.dev, kMiB, 0));
    for (VkDeviceMemory memory : old) {
        ASSERT_NE(memory, VK_NULL_HANDLE);
        prosper::test::release_transient_render_memory(ctx.dev, memory);
    }
    const VkDeviceMemory first =
        prosper::test::allocate_transient_render_memory(ctx.dev, 4 * kMiB, 0);
    ASSERT_NE(first, VK_NULL_HANDLE);
    prosper::test::release_transient_render_memory(ctx.dev, first);
    const uint64_t hits = prosper::test::render_memory_pool_stats().hits;
    const VkDeviceMemory again =
        prosper::test::allocate_transient_render_memory(ctx.dev, 4 * kMiB, 0);
    EXPECT_EQ(prosper::test::render_memory_pool_stats().hits, hits + 1);
    EXPECT_LE(prosper::test::render_memory_pool_stats().cached_bytes, 8 * kMiB);
    prosper::test::release_transient_render_memory(ctx.dev, again);
}

}  // namespace
