// metadata_reset_in_place.hpp -- a dispatch that stores texels into a compressed image leaves it
// uncompressed, and its metadata has to say so. The GPU writes that with the dispatch itself: work
// before it may still use the old metadata, which the CPU would have to wait for. Only where the GPU
// stores the texels, too: if the CPU then fails to store them, the metadata must not say they are there.
#pragma once
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/known_fills.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_compute_bound_resources.hpp"
#include "shared/live/storage_dcc_plane.hpp"

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <vector>

namespace prosper::frontend {

inline std::atomic<uint64_t>& metadata_resets_in_place() {
    static std::atomic<uint64_t> resets{0};
    return resets;
}

template <class Context>
void prepare_metadata_resets(Context& ctx, std::vector<BoundImage>& images) {
    if (!results_stored_in_place()) return;
    for (BoundImage& bi : images) {
        const auto* r = bi.resource;
        const uint64_t bytes = bi.dcc.bytes;
        if (!r || !bi.storage_writeback || !bi.tail_store || bi.alias_of != SIZE_MAX ||
            bi.imported || bi.overlaps_other_output || !bi.dcc.in_guest_memory || !bytes ||
            (r->metadata_addr | bytes) % 4 || storage_dcc_plane_is_uncompressed(bi.dcc))
            continue;
        const auto window = ctx.guest_memory.window(r->metadata_addr, bytes);
        if (!window) continue;
        ctx.guest_pages_needed.add(ctx.guest_memory, r->metadata_addr, bytes, true);
        bi.metadata_reset = window.buffer;
        bi.metadata_reset_offset = window.offset;
        metadata_resets_in_place().fetch_add(1, std::memory_order_relaxed);
    }
}

// For a dispatch that reached the GPU and failed afterwards.
inline void announce_metadata_reset(const BoundImage& image) {
    if (image.metadata_reset)
        prosper::gpu::notify_guest_gpu_write(image.resource->metadata_addr, image.dcc.bytes);
}

inline void record_metadata_resets(VkCommandBuffer command, const std::vector<BoundImage>& images) {
    const auto barrier = [&](VkPipelineStageFlags from, VkAccessFlags written,
                             VkPipelineStageFlags to, VkAccessFlags used) {
        const VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, written, used};
        vkCmdPipelineBarrier(command, from, to, 0, 1, &memory, 0, nullptr, 0, nullptr);
    };
    constexpr VkPipelineStageFlags kShaders = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                              VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                              VK_PIPELINE_STAGE_TRANSFER_BIT;
    bool any = false;
    for (const BoundImage& bi : images) {
        if (!bi.metadata_reset) continue;
        if (!any)
            barrier(kShaders, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT);
        any = true;
        vkCmdFillBuffer(command, bi.metadata_reset, bi.metadata_reset_offset, bi.dcc.bytes, ~0u);
    }
    if (any)
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                kShaders | VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
}

}   // namespace prosper::frontend
