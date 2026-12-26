// Same-TU companion of render_runner.h, inside prosper::test: pixels a 2D colour slot starts from
// when they arrive through the CPU. A volume slot's are VolumeContentsUpload (render_volume_slots.h).
#pragma once

// One staging buffer per seeded slot. Split segments rely on these whenever a slot is not
// persistent: it is the only channel by which a later physical pass inherits an earlier one's
// pixels.
struct ColorSeedUploads {
    std::array<VkBuffer, prosper::gpu::kColorTargetCount> buffers{};
    std::array<VkDeviceMemory, prosper::gpu::kColorTargetCount> memories{};

    // Copies `pixels` into the whole of `image` and leaves it ready to be LOADed.
    template <class PickMemoryType>
    void record(VkDevice dev, VkCommandBuffer cmd, uint32_t slot, VkImage image,
                const uint8_t* pixels, VkDeviceSize bytes, VkExtent2D extent,
                PickMemoryType&& pick) {
        if (!pixels || !bytes) return;
        VkBufferCreateInfo sci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        sci.size = bytes;
        sci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vkCreateBuffer(dev, &sci, nullptr, &buffers[slot]);
        if (!buffers[slot]) return;
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(dev, buffers[slot], &requirements);
        memories[slot] = allocate_transient_render_memory(
            dev, requirements.size,
            pick(requirements.memoryTypeBits,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
        if (!memories[slot]) {
            vkDestroyBuffer(dev, buffers[slot], nullptr);
            buffers[slot] = VK_NULL_HANDLE;
            return;
        }
        vkBindBufferMemory(dev, buffers[slot], memories[slot], 0);
        void* mapped = nullptr;
        vkMapMemory(dev, memories[slot], 0, bytes, 0, &mapped);
        std::memcpy(mapped, pixels, static_cast<size_t>(bytes));
        vkUnmapMemory(dev, memories[slot]);
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.image = image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {extent.width, extent.height, 1};
        vkCmdCopyBufferToImage(cmd, buffers[slot], image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                               &copy);
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask =
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &barrier);
    }

    // Once the pass has completed.
    void release(VkDevice dev) {
        for (uint32_t slot = 0; slot < buffers.size(); ++slot) {
            if (buffers[slot]) vkDestroyBuffer(dev, buffers[slot], nullptr);
            if (memories[slot]) release_transient_render_memory(dev, memories[slot]);
        }
        *this = {};
    }
};
