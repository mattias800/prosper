// tail_store_in_place.hpp -- the smallest mip levels of a surface share one 64 KiB block of guest
// memory, the mip tail. The GPU stores such a level there itself: it writes the texels of that level
// and nothing else of the block, so there is no result to keep or to copy, and nobody waits.
#pragma once
#include "gpu/resources/shader_resources.hpp"
#include "diagnostics/env_cache.hpp"
#include "shared/live/gpu_retile.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_compute_bound_resources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <mutex>

namespace prosper::frontend {

// Whether a whole image is stored in guest memory by the GPU where that is possible. A test of the other
// way, where the result is kept in a buffer of its own until somebody reads it, turns this off.
inline bool& results_stored_in_place() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    static bool enabled = !PROSPER_ENV_ON("PROSPER_NO_TILED_STORE_IN_PLACE");
    return enabled;
}

// Two levels in one block, neither of which stores a texel of the other.
inline bool separate_tail_levels(const prosper::gpu::ShaderResource& a,
                                 const prosper::gpu::ShaderResource& b) {
    if (!a.in_mip_tail || !b.in_mip_tail || a.gpu_addr != b.gpu_addr || a.host_data ||
        b.host_data || a.layer_mip_offset_bytes || b.layer_mip_offset_bytes || a.depth != 1 ||
        b.depth != 1 || a.tile_mode != b.tile_mode || a.format != b.format ||
        a.num_components != b.num_components)
        return false;
    return a.mip_tail_x + a.width <= b.mip_tail_x || b.mip_tail_x + b.width <= a.mip_tail_x ||
           a.mip_tail_y + a.height <= b.mip_tail_y || b.mip_tail_y + b.height <= a.mip_tail_y;
}

// `bi.retile_parameters` describe the surface: bind its conversion from `linear` to guest memory itself.
template <class Context>
bool bind_store_in_place(Context& ctx, BoundImage& bi, VkBuffer linear,
                         const VkPhysicalDeviceLimits& limits) {
    const auto* r = bi.resource;
    const GpuRetileParameters& p = bi.retile_parameters;
    const auto window = ctx.guest_memory.window(r->gpu_addr, bi.guest_bytes);
    if (!window || window.offset % limits.minStorageBufferOffsetAlignment) return false;
    GpuRetilePipeline& pipeline = ctx.retile_pipelines[size_t(p.kind)];
    {
        const std::lock_guard<std::timed_mutex> lock(ctx.pipeline_cache_mutex);
        if (pipeline.initialize(ctx.device, ctx.pipeline_cache, p.kind) != VK_SUCCESS) return false;
    }
    if (pipeline.bind(linear, window.buffer, p, bi.retile_pool, bi.retile_set, VK_NULL_HANDLE,
                      VK_NULL_HANDLE, VK_NULL_HANDLE, 0, window.offset) != VK_SUCCESS) {
        prosper::gpu::descriptor_pool_cache().release(ctx.device, bi.retile_pool);
        bi.retile_pool = VK_NULL_HANDLE;
        bi.retile_set = VK_NULL_HANDLE;
        return false;
    }
    ctx.guest_pages_needed.add(ctx.guest_memory, r->gpu_addr, bi.guest_bytes, true);
    bi.tail_store = window.buffer;
    return true;
}

// `linear` receives the row-major texels. False: the CPU stores the level.
template <class Context>
bool prepare_tail_store(Context& ctx, BoundImage& bi, VkBuffer linear, uint64_t linear_bytes,
                        const VkPhysicalDeviceLimits& limits) {
    const auto* r = bi.resource;
    if (!r || !r->in_mip_tail || !linear || !bi.storage_writeback || bi.alias_of != SIZE_MAX ||
        bi.imported || bi.storage_write_mask || !bi.exact_storage_bytes() ||
        bi.overlaps_other_output || r->host_data || !r->gpu_addr || r->layer_mip_offset_bytes ||
        r->sample_count > 1 || r->depth != 1 || (r->img_dim != 1 && r->img_dim != 5) ||
        bi.array_layers != 1 || bi.texel_depth != 1 || bi.mip_levels != 1)
        return false;
    const uint32_t bpe =
        storage_image_guest_texel_bytes(r->format, r->num_components ? r->num_components : 1u);
    GpuRetileParameters& p = bi.retile_parameters;
    if (!p.initialize_tail(*r, bpe, limits) || p.linear_bytes != linear_bytes ||
        p.tiled_bytes != bi.guest_bytes)
        return false;
    return bind_store_in_place(ctx, bi, linear, limits);
}

// A whole tiled surface whose layout `bi.retile_parameters` holds. Guest memory then has the result as
// soon as the GPU is done: nothing is kept beside it, no page is hidden, and nobody copies it home.
template <class Context>
bool prepare_tiled_store(Context& ctx, BoundImage& bi, VkBuffer linear, bool discrete,
                         const VkPhysicalDeviceLimits& limits) {
    const auto* r = bi.resource;
    return results_stored_in_place() && !discrete && r->tile_mode && !r->host_data && r->gpu_addr &&
           !bi.overlaps_other_output && r->sample_count <= 1 &&
           bind_store_in_place(ctx, bi, linear, limits);
}

}   // namespace prosper::frontend
