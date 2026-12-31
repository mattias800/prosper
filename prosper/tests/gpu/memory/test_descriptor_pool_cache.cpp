// A finished pass's descriptor pool serves the next pass of about the same size, sets and all.
#include "../../fixtures/render_runner.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace prosper::test {
using prosper::gpu::DescriptorPoolCache;
namespace {

class DescriptorPools : public ::testing::Test {
protected:
    void SetUp() override {
        if (!ctx_.ok) GTEST_SKIP() << "no Vulkan device";
        VkDescriptorSetLayoutBinding binding{};
        binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_ALL;
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount = 1;
        info.pBindings = &binding;
        ASSERT_EQ(vkCreateDescriptorSetLayout(ctx_.dev, &info, nullptr, &layout_), VK_SUCCESS);
    }
    void TearDown() override {
        if (layout_) vkDestroyDescriptorSetLayout(ctx_.dev, layout_, nullptr);
    }
    bool allocate(VkDescriptorPool pool, uint32_t sets) {
        const std::vector<VkDescriptorSetLayout> layouts(sets, layout_);
        std::vector<VkDescriptorSet> out(sets);
        VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        info.descriptorPool = pool;
        info.descriptorSetCount = sets;
        info.pSetLayouts = layouts.data();
        return vkAllocateDescriptorSets(ctx_.dev, &info, out.data()) == VK_SUCCESS;
    }

    const RenderVkCtx& ctx_ = render_vk_ctx();
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
};

TEST_F(DescriptorPools, AReturnedPoolServesASimilarPassFromEmpty) {
    DescriptorPoolCache cache;
    const auto first = DescriptorPoolCache::rounded(40, 60, 1, 1);
    const auto similar = DescriptorPoolCache::rounded(64, 50, 9, 2);
    ASSERT_EQ(first, similar);
    const VkDescriptorPool pool = cache.acquire(ctx_.dev, first);
    ASSERT_NE(pool, VK_NULL_HANDLE);
    ASSERT_TRUE(allocate(pool, 64));
    const VkDescriptorPool other = cache.acquire(ctx_.dev, first);
    EXPECT_NE(other, pool) << "a pool in use is nobody else's";
    cache.release(ctx_.dev, pool);
    const VkDescriptorPool again = cache.acquire(ctx_.dev, similar);
    EXPECT_EQ(again, pool);
    EXPECT_TRUE(allocate(again, 64)) << "the earlier pass's sets are gone";
    EXPECT_EQ(cache.stats().created, 2u);
    EXPECT_EQ(cache.stats().reused, 1u);
    vkDestroyDescriptorPool(ctx_.dev, again, nullptr);
    vkDestroyDescriptorPool(ctx_.dev, other, nullptr);
}

TEST_F(DescriptorPools, ADestroyedDeviceTakesItsIdlePoolsAlong) {
    DescriptorPoolCache cache;
    const auto size = DescriptorPoolCache::rounded(1, 4, 0, 1);
    cache.release(ctx_.dev, cache.acquire(ctx_.dev, size));
    ASSERT_EQ(cache.stats().idle, 1u);
    cache.forget(ctx_.dev);
    EXPECT_EQ(cache.stats().idle, 0u);
}

TEST_F(DescriptorPools, IdlePoolsAreBounded) {
    DescriptorPoolCache cache;
    const auto size = DescriptorPoolCache::rounded(1, 1, 1, 1);
    std::vector<VkDescriptorPool> pools(DescriptorPoolCache::kMaxIdle + 3);
    for (VkDescriptorPool& pool : pools) pool = cache.acquire(ctx_.dev, size);
    for (VkDescriptorPool pool : pools) cache.release(ctx_.dev, pool);
    EXPECT_EQ(cache.stats().idle, DescriptorPoolCache::kMaxIdle);
    for (size_t i = 3; i < pools.size(); ++i) vkDestroyDescriptorPool(ctx_.dev, pools[i], nullptr);
}

}  // namespace
}  // namespace prosper::test
