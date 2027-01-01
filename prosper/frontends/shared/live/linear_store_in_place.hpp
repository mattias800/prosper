// linear_store_in_place.hpp -- the GPU stores a linear image where the guest keeps it: one copy of its
// texels, which leaves the padding of the rows alone. Nobody waits for the dispatch, as with the levels
// of a mip tail (tail_store_in_place.hpp). On a discrete GPU a large image of whole pages with tight rows
// keeps a buffer of its own, whose pages can wait for a reader (gpu_retile.hpp).
#pragma once
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_compute_bound_resources.hpp"
#include "shared/live/tail_store_in_place.hpp"

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>

namespace prosper::frontend {

inline std::atomic<uint64_t>& linear_stores_in_place() {
    static std::atomic<uint64_t> stores{0};
    return stores;
}

inline bool keeps_its_own_linear_buffer(const BoundImage& bi) {
    return !bi.guest_row_pitch && bi.guest_bytes >= uint64_t{17} * 4096 &&
           !((bi.resource->gpu_addr | bi.guest_bytes) & 4095u);
}
// A test that looks at the kept image of a small result turns this off.
inline bool& linear_stores_enabled() {
    static bool enabled = true;
    return enabled;
}

// False: the image is stored some other way.
template <class Context>
bool prepare_linear_store(Context& ctx, BoundImage& bi, bool discrete) {
    const auto* r = bi.resource;
    if (!r || r->tile_mode || r->in_mip_tail || !bi.storage_writeback || bi.alias_of != SIZE_MAX ||
        bi.imported || bi.storage_write_mask || !bi.exact_storage_bytes() ||
        bi.overlaps_other_output || r->host_data || !r->gpu_addr || r->layer_mip_offset_bytes ||
        r->sample_count > 1 || r->depth != 1 || (r->img_dim != 1 && r->img_dim != 5) ||
        bi.array_layers != 1 || bi.texel_depth != 1 || bi.mip_levels != 1 ||
        ((discrete || !results_stored_in_place()) && keeps_its_own_linear_buffer(bi)) ||
        !linear_stores_enabled())
        return false;
    const uint32_t texel =
        storage_image_guest_texel_bytes(r->format, r->num_components ? r->num_components : 1u);
    const uint64_t row = uint64_t{r->width} * texel;
    const uint64_t pitch = bi.guest_row_pitch ? bi.guest_row_pitch : row;
    if (!texel || !r->height || pitch < row || pitch % texel || r->gpu_addr % texel ||
        pitch * (r->height - 1u) + row > bi.guest_bytes)
        return false;
    const auto window = ctx.guest_memory.window(r->gpu_addr, bi.guest_bytes);
    if (!window || window.offset % texel) return false;
    bi.linear_store = {};
    bi.linear_store.bufferOffset = window.offset;
    bi.linear_store.bufferRowLength = static_cast<uint32_t>(pitch / texel);
    bi.linear_store.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bi.linear_store.imageExtent = {r->width, r->height, 1};
    ctx.guest_pages_needed.add(ctx.guest_memory, r->gpu_addr, bi.guest_bytes, true);
    bi.tail_store = window.buffer;
    return true;
}

// The image is in TRANSFER_SRC_OPTIMAL.
inline void record_linear_store(VkCommandBuffer command, const BoundImage& bi) {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    vkCmdCopyImageToBuffer(command, bi.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, bi.tail_store,
                           1, &bi.linear_store);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                         &barrier, 0, nullptr, 0, nullptr);
    linear_stores_in_place().fetch_add(1, std::memory_order_relaxed);
}

}   // namespace prosper::frontend
