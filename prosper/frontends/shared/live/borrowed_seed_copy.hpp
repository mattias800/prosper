#pragma once
// Fills a sampled image from the kept storage image, or images, that its binding borrowed.
#include "shared/live/live_compute_bound_resources.hpp"
#include <cstdint>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::frontend {
// A kept storage image rests in GENERAL and returns to it. A layer without a source keeps its texels,
// so the target must then be a kept image too (`bi.persistent`).
inline void record_borrowed_seed_copy(VkCommandBuffer command, const BoundImage& bi,
                                      VkExtent3D extent) {
    struct Source {
        VkImage image;
        uint32_t first_layer, layers;
    };
    std::vector<Source> sources;
    if (bi.layer_seeds.empty()) sources.push_back({bi.compute_transfer_seed, 0, bi.array_layers});
    for (uint32_t l = 0; l < bi.layer_seeds.size(); ++l)
        if (bi.layer_seeds[l].image) sources.push_back({bi.layer_seeds[l].image, l, 1});

    const auto barrier = [](VkImage image, uint32_t layers, VkAccessFlags from, VkAccessFlags to,
                            VkImageLayout old_layout, VkImageLayout new_layout) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = from;
        b.dstAccessMask = to;
        b.oldLayout = old_layout;
        b.newLayout = new_layout;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
        return b;
    };
    std::vector<VkImageMemoryBarrier> before, after;
    before.reserve(sources.size() + 1);
    after.reserve(sources.size() + 1);
    for (const Source& s : sources) {
        before.push_back(barrier(s.image, s.layers,
                                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                 VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL));
        after.push_back(barrier(s.image, s.layers, VK_ACCESS_TRANSFER_READ_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL));
    }
    before.push_back(barrier(bi.image, bi.array_layers,
                             bi.persistent ? VK_ACCESS_SHADER_READ_BIT : 0u,
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                             bi.persistent ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
    after.push_back(barrier(bi.image, bi.array_layers, VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_LAYOUT_GENERAL));
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(before.size()), before.data());
    for (const Source& s : sources) {
        VkImageCopy copy{};
        copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, s.layers};
        copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, s.first_layer, s.layers};
        copy.extent = extent;
        vkCmdCopyImage(command, s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, bi.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    }
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(after.size()), after.data());
}
}   // namespace prosper::frontend
