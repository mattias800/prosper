// The GPU copies of the launch records of merged-NGG draws. A mesh keeps its records between
// frames (gpu/execute/ngg_subgroup_geometry.hpp), so its copy is written once and read by every
// pass that draws it, instead of once per draw.
//
// Included by render_runner.h only, before ngg_subgroup_gpu.h.
#pragma once

struct NggLaunchSlice {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0, bytes = 0;
};

// Process lifetime, like the render context: chunks are never destroyed, and what a slice gives
// back is joined with its free neighbours. The geometry cache bounds what is in use.
class NggLaunchStore {
public:
    static NggLaunchStore& instance() {
        // Leaked on purpose: a slice can be given back while the process exits.
        static NggLaunchStore& store = *new NggLaunchStore;
        return store;
    }

    // The copy of `launch`, or an empty slice when there is no memory for one. It lives as long as
    // `launch` does: a batch that reads it holds the draw.
    NggLaunchSlice of(const RenderVkCtx& ctx, const prosper::gpu::NggLaunchWords& launch) {
        const std::scoped_lock lock(mutex_);
        if (!launch.device) launch.device = upload(ctx, launch.words);
        const auto* lease = static_cast<const Lease*>(launch.device.get());
        if (!lease) return {};
        return {lease->chunk->buffer, lease->offset, launch.words.size() * sizeof(uint32_t)};
    }

    struct Stats {
        uint64_t uploads = 0;
        size_t chunks = 0;
        VkDeviceSize used_bytes = 0;
    };
    Stats stats() const {
        const std::scoped_lock lock(mutex_);
        return {uploads_, chunks_.size(), used_bytes_};
    }

private:
    static constexpr VkDeviceSize kChunkBytes = 16u << 20;

    struct Chunk {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* mapped = nullptr;
        std::map<VkDeviceSize, VkDeviceSize> free;   // offset -> bytes, never two that touch
    };
    struct Lease {
        Chunk* chunk = nullptr;
        VkDeviceSize offset = 0, bytes = 0;
    };

    std::shared_ptr<const void> upload(const RenderVkCtx& ctx, const std::vector<uint32_t>& words) {
        const VkDeviceSize align =
            std::max<VkDeviceSize>(256u, ctx.detile_limits.minStorageBufferOffsetAlignment);
        const VkDeviceSize wanted = words.size() * sizeof(uint32_t);
        const VkDeviceSize bytes =
            (std::max<VkDeviceSize>(wanted, 4u) + align - 1u) / align * align;
        Lease found;
        for (const auto& chunk : chunks_) {
            found = take(*chunk, bytes);
            if (found.chunk) break;
        }
        if (!found.chunk) {
            auto chunk = create(ctx, std::max(kChunkBytes, bytes));
            if (!chunk) return nullptr;
            chunks_.push_back(std::move(chunk));
            found = take(*chunks_.back(), bytes);
        }
        std::memcpy(found.chunk->mapped + found.offset, words.data(), static_cast<size_t>(wanted));
        ++uploads_;
        used_bytes_ += bytes;
        return {new Lease(found), [this](const Lease* lease) {
                    give_back(*lease);
                    delete lease;
                }};
    }

    // Without a chunk when none of its holes is large enough.
    static Lease take(Chunk& chunk, VkDeviceSize bytes) {
        const auto hole = std::ranges::find_if(
            chunk.free, [&](const auto& range) { return range.second >= bytes; });
        if (hole == chunk.free.end()) return {};
        const auto [offset, size] = *hole;
        chunk.free.erase(hole);
        if (size > bytes) chunk.free.emplace(offset + bytes, size - bytes);
        return {.chunk = &chunk, .offset = offset, .bytes = bytes};
    }

    void give_back(const Lease& lease) {
        const std::scoped_lock lock(mutex_);
        used_bytes_ -= lease.bytes;
        auto& free = lease.chunk->free;
        VkDeviceSize begin = lease.offset, end = lease.offset + lease.bytes;
        auto next = free.lower_bound(begin);
        if (next != free.end() && next->first == end) {
            end += next->second;
            next = free.erase(next);
        }
        if (next != free.begin()) {
            const auto before = std::prev(next);
            if (before->first + before->second == begin) {
                begin = before->first;
                free.erase(before);
            }
        }
        free.emplace(begin, end - begin);
    }

    static std::unique_ptr<Chunk> create(const RenderVkCtx& ctx, VkDeviceSize bytes) {
        auto chunk = std::make_unique<Chunk>();
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (vkCreateBuffer(ctx.dev, &info, nullptr, &chunk->buffer) != VK_SUCCESS) return nullptr;
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(ctx.dev, chunk->buffer, &requirements);
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate.allocationSize = requirements.size;
        allocate.memoryTypeIndex = render_memory_type(ctx.phys, requirements.memoryTypeBits,
                                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        void* mapped = nullptr;
        if (allocate.memoryTypeIndex == UINT32_MAX ||
            prosper::gpu::allocate_device_memory(ctx.dev, &allocate, &chunk->memory) !=
                VK_SUCCESS ||
            vkBindBufferMemory(ctx.dev, chunk->buffer, chunk->memory, 0) != VK_SUCCESS ||
            vkMapMemory(ctx.dev, chunk->memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
            if (chunk->memory) prosper::gpu::free_device_memory(ctx.dev, chunk->memory);
            vkDestroyBuffer(ctx.dev, chunk->buffer, nullptr);
            return nullptr;
        }
        chunk->mapped = static_cast<uint8_t*>(mapped);
        chunk->free.emplace(0, bytes);
        return chunk;
    }

    mutable std::mutex mutex_;
    std::vector<std::unique_ptr<Chunk>> chunks_;
    uint64_t uploads_ = 0;
    VkDeviceSize used_bytes_ = 0;
};
