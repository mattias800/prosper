// volume_store_in_place.hpp -- the GPU writes a volume that the renderer drew to guest memory itself.
//
// The texels go from the image to a buffer, and the re-tiling shader puts them where the guest keeps
// them. Where later data owns part of the footprint, the tiled volume goes to a second buffer first and
// only the volume's own parts are copied. Nobody waits: who reads the bytes does.
#pragma once
#include "gpu/execute/renderer_volume_publication.hpp"
#include "shared/live/gpu_retile.hpp"
#include "shared/live/live_compute_bound_resources.hpp"

#include <vulkan/vulkan.h>

#include <atomic>
#include <functional>
#include <mutex>
#include <span>
#include <vector>

namespace prosper::frontend {

// For tests.
inline std::atomic<uint64_t>& volumes_stored_by_gpu() {
    static std::atomic<uint64_t> count{0};
    return count;
}

// A copy of the image's texels to `buffer`, behind everything before it. The image keeps its layout.
inline void record_image_texels(VkCommandBuffer command, VkImage image, VkImageLayout layout,
                                VkBuffer buffer, std::span<const VkBufferImageCopy> copies) {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = layout;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    // An earlier store into the same memory comes first, too.
    VkMemoryBarrier stores{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    stores.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    stores.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &stores, 0, nullptr, 1, &barrier);
    vkCmdCopyImageToBuffer(command, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
                           static_cast<uint32_t>(copies.size()), copies.data());
    barrier.srcAccessMask = 0;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.newLayout = layout;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1,
                         &barrier);
}

// Everything one such store uses. `objects` lives until the GPU is done with it.
struct VolumeStore {
    BoundImage& objects;
    GpuRetileParameters parameters{};
    const GpuRetilePipeline* pipeline = nullptr;
    VkBuffer guest = VK_NULL_HANDLE;
    VkDeviceSize guest_offset = 0;
    std::vector<VkBufferCopy> parts;   // empty: the whole footprint is stored at once

    // False: the CPU has to do it.
    template <class Context>
    bool prepare(Context& ctx, const prosper::gpu::VolumeGuestLayout& volume, uint64_t addr,
                 uint64_t bytes, const prosper::gpu::VolumeParts& wanted) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(ctx.physical, &properties);
        const auto window = ctx.guest_memory.window(addr, bytes);
        // Without memory of its own kind (see retile_output_memory_type) there is no place for texels.
        if (!window || retile_output_memory_type(ctx.memory, ~0u) == UINT32_MAX ||

            !parameters.initialize_volume(volume.width, volume.height, volume.depth,
                                          volume.bytes_per_texel, volume.tile_mode,
                                          properties.limits) ||
            parameters.tiled_bytes != bytes)
            return false;
        guest = window.buffer;
        guest_offset = window.offset;
        const bool whole = wanted == prosper::gpu::VolumeParts{{addr, bytes}};
        if (whole && guest_offset % properties.limits.minStorageBufferOffsetAlignment) return false;
        for (const auto& [begin, size] : wanted) {
            if (begin < addr || size > bytes || begin - addr > bytes - size) return false;
            if (!whole && size)
                parts.push_back({begin - addr, guest_offset + (begin - addr), size});
        }
        GpuRetilePipeline& tiler = ctx.retile_pipelines[size_t(parameters.kind)];
        {
            const std::lock_guard<std::timed_mutex> lock(ctx.pipeline_cache_mutex);
            if (tiler.initialize(ctx.device, ctx.pipeline_cache, parameters.kind) != VK_SUCCESS)
                return false;
        }
        pipeline = &tiler;
        if (!objects.retile_device_linear.create(ctx, parameters.linear_bytes, "a drawn volume") ||
            (!whole &&
             !objects.retile_device_output.create(ctx, parameters.tiled_bytes, "a tiled volume")))
            return false;
        return tiler.bind(objects.retile_device_linear.buffer,
                          whole ? guest : objects.retile_device_output.buffer, parameters,
                          objects.retile_pool, objects.retile_set, VK_NULL_HANDLE, VK_NULL_HANDLE,
                          VK_NULL_HANDLE, 0, whole ? guest_offset : 0) == VK_SUCCESS;
    }

    void record(VkCommandBuffer command, VkImage image, VkImageLayout layout,
                const prosper::gpu::VolumeGuestLayout& volume,
                const std::function<void()>& open_pages) const {
        open_pages();
        VkBufferImageCopy texels{};
        texels.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        texels.imageExtent = {volume.width, volume.height, volume.depth};
        record_image_texels(command, image, layout, objects.retile_device_linear.buffer,
                            {&texels, 1});
        const VkBuffer tiled = objects.retile_device_output.buffer;
        pipeline->record(command, objects.retile_device_linear.buffer, tiled ? tiled : guest,
                         objects.retile_set, parameters);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        if (!parts.empty()) {
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0,
                                 nullptr);
            vkCmdCopyBuffer(command, tiled, guest, static_cast<uint32_t>(parts.size()),
                            parts.data());
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        barrier.dstAccessMask =
            VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(command,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                             &barrier, 0, nullptr, 0, nullptr);
        volumes_stored_by_gpu().fetch_add(1, std::memory_order_relaxed);
    }
};

}   // namespace prosper::frontend
