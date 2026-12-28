// Copies the exact bits of an image to one that Vulkan cannot copy it to directly: a depth or stencil
// plane to an integer image, a packed float image to its 32-bit words. The way is image, buffer, image.
//
// On a discrete GPU that buffer has to be in the card's own memory. The host staging buffer of the
// binding works too, but then the texels cross the bus twice, and an RTX 4090 took 5.2 ms to write a
// 3200x1800 stencil plane (5.5 MiB) to host memory and 0.06 ms to its own.
#pragma once
#include "gpu/execute/host_read_barrier.hpp"
#include "shared/live/discrete_compute_memory.hpp"
#include "shared/live/gpu_retile.hpp"

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>

namespace prosper::frontend {

// Bridged copies that never left the card. For tests.
inline std::atomic<uint64_t>& bridged_copies_on_device() {
    static std::atomic<uint64_t> count{0};
    return count;
}

// `source` is in TRANSFER_SRC_OPTIMAL and `target` in TRANSFER_DST_OPTIMAL; both have the same texel
// size, one level and one layer. `on_card` is an unused buffer that has to live until the command
// buffer completes. Afterwards `staging` may be written again.
template <class Context>
void record_bridged_image_copy(Context& ctx, bool discrete, VkCommandBuffer command, VkImage source,
                               VkImageAspectFlags source_aspect, VkImage target, VkExtent3D extent,
                               VkBuffer staging, VkDeviceSize bytes, RetileDeviceBuffer& on_card) {
    if (compute_device_buffers_enabled())
        on_card.prepare(ctx, discrete, UINT32_MAX, bytes, "an image copy");
    const VkBuffer bridge = on_card.buffer ? on_card.buffer : staging;
    record_recycled_output_barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {source_aspect, 0, 0, 1};
    region.imageExtent = extent;
    vkCmdCopyImageToBuffer(command, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, bridge, 1,
                           &region);
    // Nobody maps the staging buffer for this binding, but its allocation returns to the shared pool
    // of mapped memory. A later binding reads what it holds to decide whether an upload is needed.
    if (bridge == staging) prosper::gpu::record_host_read_barrier(command, staging);   // #3249
    VkBufferMemoryBarrier ready{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    ready.srcQueueFamilyIndex = ready.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ready.buffer = bridge;
    ready.size = bytes;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         0, nullptr, 1, &ready, 0, nullptr);
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vkCmdCopyBufferToImage(command, bridge, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &region);
    if (bridge != staging) {
        bridged_copies_on_device().fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // The result of the dispatch may be written to the same staging buffer later.
    ready.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    ready.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         0, nullptr, 1, &ready, 0, nullptr);
}

}   // namespace prosper::frontend
