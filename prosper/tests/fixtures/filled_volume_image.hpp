#pragma once
// A 3D image on the shared render device with known texels, in GENERAL layout: what the renderer
// would hold after drawing a volume.
#include "fixtures/render_runner.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace prosper::test {

class FilledVolumeImage {
public:
    FilledVolumeImage(VkFormat format, uint32_t width, uint32_t height, uint32_t depth,
                      const std::vector<uint8_t>& texels)
        : ctx_(render_vk_ctx()) {
        ok_ = ctx_.ok && create(format, {width, height, depth}) &&
              upload(texels, {width, height, depth});
    }
    ~FilledVolumeImage() {
        if (!ctx_.ok) return;
        if (pool_) vkDestroyCommandPool(ctx_.dev, pool_, nullptr);
        if (staging_) vkDestroyBuffer(ctx_.dev, staging_, nullptr);
        if (staging_memory_) vkFreeMemory(ctx_.dev, staging_memory_, nullptr);
        if (image_) vkDestroyImage(ctx_.dev, image_, nullptr);
        if (memory_) vkFreeMemory(ctx_.dev, memory_, nullptr);
    }
    FilledVolumeImage(const FilledVolumeImage&) = delete;
    FilledVolumeImage& operator=(const FilledVolumeImage&) = delete;

    bool ok() const { return ok_; }
    VkImage image() const { return image_; }
    VkDevice device() const { return ctx_.dev; }

private:
    bool allocate(const VkMemoryRequirements& need, VkMemoryPropertyFlags flags,
                  VkDeviceMemory& memory) const {
        VkPhysicalDeviceMemoryProperties types{};
        vkGetPhysicalDeviceMemoryProperties(ctx_.phys, &types);
        for (uint32_t i = 0; i < types.memoryTypeCount; ++i) {
            if (!(need.memoryTypeBits & (1u << i)) ||
                (types.memoryTypes[i].propertyFlags & flags) != flags)
                continue;
            VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            info.allocationSize = need.size;
            info.memoryTypeIndex = i;
            return vkAllocateMemory(ctx_.dev, &info, nullptr, &memory) == VK_SUCCESS;
        }
        return false;
    }
    bool create(VkFormat format, VkExtent3D extent) {
        // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization): samples is set below.
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_3D;
        info.format = format;
        info.extent = extent;
        info.mipLevels = info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (vkCreateImage(ctx_.dev, &info, nullptr, &image_) != VK_SUCCESS) return false;
        VkMemoryRequirements need{};
        vkGetImageMemoryRequirements(ctx_.dev, image_, &need);
        return allocate(need, 0, memory_) &&
               vkBindImageMemory(ctx_.dev, image_, memory_, 0) == VK_SUCCESS;
    }
    bool upload(const std::vector<uint8_t>& texels, VkExtent3D extent) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = texels.size();
        info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (vkCreateBuffer(ctx_.dev, &info, nullptr, &staging_) != VK_SUCCESS) return false;
        VkMemoryRequirements need{};
        vkGetBufferMemoryRequirements(ctx_.dev, staging_, &need);
        void* mapped = nullptr;
        if (!allocate(need,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      staging_memory_) ||
            vkBindBufferMemory(ctx_.dev, staging_, staging_memory_, 0) != VK_SUCCESS ||
            vkMapMemory(ctx_.dev, staging_memory_, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
            return false;
        std::memcpy(mapped, texels.data(), texels.size());
        vkUnmapMemory(ctx_.dev, staging_memory_);

        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.queueFamilyIndex = ctx_.qfi;
        if (vkCreateCommandPool(ctx_.dev, &pool, nullptr, &pool_) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocation.commandPool = pool_;
        allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocation.commandBufferCount = 1;
        VkCommandBuffer command = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(ctx_.dev, &allocation, &command) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(command, &begin);
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image_;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &barrier);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = extent;
        vkCmdCopyBufferToImage(command, staging_, image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                               &copy);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &barrier);
        vkEndCommandBuffer(command);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        return vkQueueSubmit(ctx_.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS &&
               vkQueueWaitIdle(ctx_.queue) == VK_SUCCESS;
    }

    const RenderVkCtx& ctx_;
    VkImage image_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE, staging_memory_ = VK_NULL_HANDLE;
    VkBuffer staging_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    bool ok_ = false;
};

}   // namespace prosper::test
