// Descriptor pools of finished passes and dispatches, kept for later ones.
//
// The user sizes a pool for its work and gives it back when the GPU has finished with it. Creating a
// pool allocates device memory in the driver; resetting it does not.
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace prosper::gpu {

// Sets, storage buffers, combined image samplers and storage images, rounded up to powers of two so
// that passes of about the same size share pools.
struct DescriptorPoolSize {
    std::array<uint32_t, 4> counts{};
    bool operator==(const DescriptorPoolSize&) const = default;
};

struct DescriptorPoolCacheStats {
    uint64_t created = 0;
    uint64_t reused = 0;
    size_t idle = 0;
};

class DescriptorPoolCache {
public:
    static constexpr size_t kMaxIdle = 512;

    static DescriptorPoolSize rounded(uint32_t sets, uint32_t buffers, uint32_t sampled,
                                      uint32_t storage_images) {
        const auto round = [](uint32_t count) {
            constexpr uint32_t kSmallest = 16;
            constexpr uint32_t kLargestPower = 1u << 31;
            return count > kLargestPower ? count : std::bit_ceil(std::max(count, kSmallest));
        };
        return {{round(sets), round(buffers), round(sampled), round(storage_images)}};
    }

    VkDescriptorPool acquire(VkDevice device, const DescriptorPoolSize& size) {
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

    // Before `device` is destroyed. Nothing of it may be in use.
    void forget(VkDevice device) {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::erase_if(idle_, [&](const Entry& entry) {
            if (entry.device != device) return false;
            vkDestroyDescriptorPool(device, entry.pool, nullptr);
            return true;
        });
    }

    DescriptorPoolCacheStats stats() {
        const std::lock_guard<std::mutex> lock(mutex_);
        DescriptorPoolCacheStats result = stats_;
        result.idle = idle_.size();
        return result;
    }

private:
    struct Entry {
        VkDevice device = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        DescriptorPoolSize size;
    };
    std::mutex mutex_;
    std::vector<Entry> idle_, in_use_;
    DescriptorPoolCacheStats stats_;
};

inline DescriptorPoolCache& descriptor_pool_cache() {
    static auto& cache = *new DescriptorPoolCache;   // used while other statics are destroyed
    return cache;
}

}   // namespace prosper::gpu
