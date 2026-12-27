// Descriptor pools of finished passes, kept for later ones.
//
// A pass sizes one pool for its draws and gives it back when the GPU has finished with it. Creating
// the pool allocates device memory in the driver, once per pass; resetting it does not.
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace prosper::test {

// Sets, storage buffers, combined image samplers and storage images, rounded up to powers of two so
// that passes of about the same size share pools.
struct RenderDescriptorPoolSize {
    std::array<uint32_t, 4> counts{};
    bool operator==(const RenderDescriptorPoolSize&) const = default;
};

struct RenderDescriptorPoolCacheStats {
    uint64_t created = 0;
    uint64_t reused = 0;
    size_t idle = 0;
};

class RenderDescriptorPoolCache {
public:
    static constexpr size_t kMaxIdle = 512;

    static RenderDescriptorPoolSize rounded(uint32_t sets, uint32_t buffers, uint32_t sampled,
                                            uint32_t storage_images) {
        const auto round = [](uint32_t count) {
            constexpr uint32_t kSmallest = 16;
            constexpr uint32_t kLargestPower = 1u << 31;
            return count > kLargestPower ? count : std::bit_ceil(std::max(count, kSmallest));
        };
        return {{round(sets), round(buffers), round(sampled), round(storage_images)}};
    }

    VkDescriptorPool acquire(VkDevice device, const RenderDescriptorPoolSize& size) {
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto found = std::find_if(idle_.rbegin(), idle_.rend(), [&](const Entry& entry) {
            return entry.device == device && entry.size == size;
        });
        VkDescriptorPool pool = VK_NULL_HANDLE;
        if (found != idle_.rend()) {
            pool = found->pool;
            idle_.erase(std::next(found).base());
            ++stats_.reused;
            // vkResetDescriptorPool has no failure to report.
            vkResetDescriptorPool(device, pool, 0);
        } else {
            const std::array<VkDescriptorPoolSize, 3> sizes = {{
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, size.counts[1]},
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, size.counts[2]},
                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, size.counts[3]},
            }};
            VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            info.maxSets = size.counts[0];
            info.poolSizeCount = static_cast<uint32_t>(sizes.size());
            info.pPoolSizes = sizes.data();
            if (vkCreateDescriptorPool(device, &info, nullptr, &pool) != VK_SUCCESS)
                return VK_NULL_HANDLE;
            ++stats_.created;
        }
        in_use_.push_back({device, pool, size});
        return pool;
    }

    // `pool` came from acquire() and the GPU has finished every use of its sets.
    void release(VkDevice device, VkDescriptorPool pool) {
        if (!pool) return;
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto found = std::find_if(in_use_.begin(), in_use_.end(), [&](const Entry& entry) {
            return entry.device == device && entry.pool == pool;
        });
        if (found == in_use_.end()) {
            vkDestroyDescriptorPool(device, pool, nullptr);
            return;
        }
        if (idle_.size() >= kMaxIdle) {   // the one unused for longest goes
            vkDestroyDescriptorPool(idle_.front().device, idle_.front().pool, nullptr);
            idle_.erase(idle_.begin());
        }
        idle_.push_back(*found);
        in_use_.erase(found);
    }

    RenderDescriptorPoolCacheStats stats() {
        const std::lock_guard<std::mutex> lock(mutex_);
        RenderDescriptorPoolCacheStats result = stats_;
        result.idle = idle_.size();
        return result;
    }

private:
    struct Entry {
        VkDevice device = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        RenderDescriptorPoolSize size;
    };
    std::mutex mutex_;
    std::vector<Entry> idle_, in_use_;
    RenderDescriptorPoolCacheStats stats_;
};

inline RenderDescriptorPoolCache& render_descriptor_pool_cache() {
    static RenderDescriptorPoolCache cache;
    return cache;
}

}   // namespace prosper::test
