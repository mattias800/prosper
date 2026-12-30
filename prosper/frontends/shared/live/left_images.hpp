// Images that a dispatch left in the image cache for the next one, newer than guest memory (#5775). The
// executor decides which (gpu/execute/result_handover.hpp); this is the backend's side.
#pragma once

#include "diagnostics/exit_census.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/result_handover.hpp"
#include "shared/live/live_compute_bound_resources.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace prosper::frontend {
struct LeftImageCensus {
    std::atomic<uint64_t> images{0}, bytes{0};

    static LeftImageCensus& get() {
        // Never destroyed: the report runs after the destructors of statics.
        static LeftImageCensus& census = *[] {
            auto* made = new LeftImageCensus;
            prosper::diagnostics::register_census(nullptr, [made] {
                const uint64_t n = made->images.load(std::memory_order_relaxed);
                if (n)
                    std::fprintf(
                        stderr,
                        "[compute-left] %llu images (%.1f GiB) were left to the next dispatch "
                        "instead of being written to guest memory\n",
                        static_cast<unsigned long long>(n),
                        static_cast<double>(made->bytes.load()) / (1024.0 * 1024 * 1024));
                return n != 0;
            });
            return made;
        }();
        return census;
    }
};

// `image` is written by `item`, and its cached copy was just acquired. Only a cached image can be left:
// that is where the next dispatch finds it. A compressed one is cached only while its control bytes all
// say "not compressed" (compute_storage_cache_gate_candidate), which is what a write would make them say.
inline bool may_be_left(const prosper::gpu::ComputeItem& item, const BoundImage& image) {
    const prosper::gpu::ShaderResource& r = *image.resource;
    return item.gives && image.storage_writeback && image.alias_of == SIZE_MAX && !image.imported &&
           image.cache_candidate && image.persistent && image.exact_storage_bytes() &&
           !image.storage_write_mask && !image.has_renderer_seed() && !r.host_data &&
           std::ranges::find(item.gives->images, r.gpu_addr) != item.gives->images.end();
}

// Whether a dispatch answers for all images that wait for it: it writes each to guest memory, or leaves
// it in turn. One that only read an image would drop the result that guest memory lacks, and one that
// fills it from guest memory (upload_skipped is false) would do so with the older contents.
inline bool holds_left_images(const std::vector<ComputeImageCacheKey>& left,
                              const std::vector<BoundImage>& images) {
    return std::ranges::all_of(left, [&](const ComputeImageCacheKey& key) {
        return std::ranges::any_of(images, [&](const BoundImage& image) {
            return (image.storage_writeback || image.left_to_next) && image.persistent &&
                   image.upload_skipped && image.alias_of == SIZE_MAX && image.cache_key == key;
        });
    });
}

// For the dispatch that takes them. One that is not waited for has a barrier for everything instead.
inline void make_left_images_visible(VkCommandBuffer command,
                                     const std::vector<BoundImage>& images) {
    if (std::ranges::none_of(images, &BoundImage::left_to_next)) return;
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         1, &barrier, 0, nullptr, 0, nullptr);
}

// `item` succeeded.
template <typename Context>
void leave_images(Context& ctx, const prosper::gpu::ComputeItem& item,
                  const std::vector<BoundImage>& images) {
    for (const BoundImage& image : images) {
        if (!image.left_to_next) continue;
        ctx.leave_image(image.cache_key);
        item.gives->left = true;
        LeftImageCensus::get().images.fetch_add(1, std::memory_order_relaxed);
        LeftImageCensus::get().bytes.fetch_add(image.guest_bytes, std::memory_order_relaxed);
    }
}
}   // namespace prosper::frontend
