#pragma once
// Fills a sampled image from the kept storage image, or images, that its binding borrowed.
#include "shared/live/live_compute_bound_resources.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::frontend {
// A kept storage image rests in GENERAL and returns to it; the renderer's image returns to the layout
// it had. `in_general` names renderer images that an earlier binding of this dispatch has put in
// GENERAL. A layer or level without a source keeps its texels, so the target must then be a kept image
// too (`bi.persistent`). `staging` holds the levels marked `upload`.
template <class InGeneral>
void record_borrowed_seed_copy(VkCommandBuffer command, const BoundImage& bi, VkExtent3D extent,
                               VkBuffer staging, const InGeneral& in_general) {
    struct Source {
        VkImage image;
        uint32_t first_layer, layers, level;
        VkImageLayout layout;
    };
    const bool levels = bi.has_level_seeds();
    const auto level_extent = [&](uint32_t level) {
        return VkExtent3D{std::max(extent.width >> level, 1u), std::max(extent.height >> level, 1u),
                          extent.depth};
    };
    std::vector<Source> sources;
    std::vector<VkBufferImageCopy> uploads;
    if (bi.layer_seeds.empty())
        sources.push_back(
            {bi.compute_transfer_seed, 0, bi.array_layers, 0, VK_IMAGE_LAYOUT_GENERAL});
    for (uint32_t l = 0; l < bi.layer_seeds.size(); ++l) {
        const BoundImage::LayerSeed& seed = bi.layer_seeds[l];
        const VkImageLayout layout = !seed.target_addr || in_general(seed.image)
                                         ? VK_IMAGE_LAYOUT_GENERAL
                                         : static_cast<VkImageLayout>(seed.target_layout);
        if (seed.image) sources.push_back({seed.image, levels ? 0 : l, 1, levels ? l : 0, layout});
        if (levels && seed.upload) {
            VkBufferImageCopy region{};
            region.bufferOffset = l ? bi.mip_staging_offsets[l] : VkDeviceSize{0};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1};
            region.imageExtent = level_extent(l);
            uploads.push_back(region);
        }
    }

    const auto barrier = [](VkImage image, uint32_t mips, uint32_t layers, VkAccessFlags from,
                            VkAccessFlags to, VkImageLayout old_layout, VkImageLayout new_layout) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = from;
        b.dstAccessMask = to;
        b.oldLayout = old_layout;
        b.newLayout = new_layout;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, layers};
        return b;
    };
    std::vector<VkImageMemoryBarrier> before, after;
    before.reserve(sources.size() + 1);
    after.reserve(sources.size() + 1);
    for (const Source& s : sources) {
        before.push_back(barrier(s.image, 1, s.layers, VK_ACCESS_MEMORY_WRITE_BIT,
                                 VK_ACCESS_TRANSFER_READ_BIT, s.layout,
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL));
        after.push_back(barrier(s.image, 1, s.layers, VK_ACCESS_TRANSFER_READ_BIT,
                                VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.layout));
    }
    before.push_back(barrier(bi.image, bi.mip_levels, bi.array_layers,
                             bi.persistent ? VK_ACCESS_SHADER_READ_BIT : 0u,
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                             bi.persistent ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
    after.push_back(barrier(bi.image, bi.mip_levels, bi.array_layers, VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_LAYOUT_GENERAL));
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(before.size()), before.data());
    for (const Source& s : sources) {
        VkImageCopy copy{};
        copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, s.layers};
        copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, s.level, s.first_layer, s.layers};
        copy.extent = level_extent(s.level);
        vkCmdCopyImage(command, s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, bi.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    }
    if (!uploads.empty())
        vkCmdCopyBufferToImage(command, staging, bi.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(uploads.size()), uploads.data());
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(after.size()), after.data());
}
}   // namespace prosper::frontend
