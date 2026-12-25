// A compute dispatch that writes a volume the renderer drew last (#4652). Its storage image starts as
// a GPU copy of the renderer's image. The alternative is a publication: a readback with a CPU wait,
// tiling into guest memory, and an upload of the same bytes.
//
// Correct because the dispatch's own writeback covers the same guest footprint completely. Until it
// has, guest memory stays marked as stale (the renderer keeps its claim), so a dispatch that fails
// leaves everything as it was.
#pragma once

#include "diagnostics/env_cache.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_compute_bound_resources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <limits>

namespace prosper::frontend {

// The whole of one volume, written as native texels: the only binding whose writeback replaces
// every byte the renderer may claim.
inline bool volume_seed_shape(const BoundImage& image, const prosper::gpu::ShaderResource& r,
                              const prosper::gpu::SpirvDescriptorBinding& declared) {
    return image.storage && image.storage_writeback && !image.storage_write_mask &&
           (image.native_float_storage || image.native_uint_storage) && r.img_dim == 2 &&
           r.depth > 1 && image.texel_depth == r.depth && image.array_layers == 1 &&
           declared.image_dim == 2u && !declared.image_arrayed && !declared.image_multisampled &&
           r.tile_mode && r.sample_count == 1 && !r.host_data && !r.in_mip_tail &&
           !r.mip_chain_base_level && !r.layer_mip_offset_bytes && !r.layer_stride_bytes &&
           !r.linear_row_pitch_bytes &&
           prosper::gpu::shader_resource_compute_mip_chain_levels(r) == 1;
}

// Takes the renderer's image as `image`'s seed. On false nothing is held and the caller publishes.
inline bool seed_from_claimed_volume(BoundImage& image, const prosper::gpu::ShaderResource& r,
                                     const prosper::gpu::SpirvDescriptorBinding& declared,
                                     VkFormat storage_format, VkDevice device) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    if (PROSPER_ENV_ON("PROSPER_NO_VOLUME_SEED") || !volume_seed_shape(image, r, declared))
        return false;
    const uint32_t packed_bytes = prosper::gpu::packed_image_texel_bytes(r.format);
    const uint32_t texel_bytes = packed_bytes ? packed_bytes
                                              : prosper::gpu::data_format_bytes(r.format) *
                                                    (r.num_components ? r.num_components : 1u);
    prosper::gpu::LiveTargetImageRequest request{.width = r.width, .height = r.height};
    request.volume_depth = r.depth;
    request.volume_tile_mode = r.tile_mode;
    request.volume_texel_bytes = texel_bytes;
    request.volume_guest_bytes =
        prosper::gpu::tiled_volume_bytes(r.width, r.height, r.depth, r.tile_mode, texel_bytes);
    if (!request.volume_guest_bytes ||
        request.volume_guest_bytes > std::numeric_limits<uint32_t>::max())
        return false;
    prosper::gpu::LiveTargetImageImport source;
    const bool available =
        prosper::gpu::import_live_render_target_image(r.gpu_addr, request, source);
    image.standalone_seed_decision = prosper::gpu::live_target_import_refusal_name(source.refusal);
    if (!available) return false;
    if (source.device != static_cast<void*>(device) || !source.transfer_src ||
        source.component_order_bgra ||
        source.native_format != static_cast<uint32_t>(storage_format) ||
        source.layout == VK_IMAGE_LAYOUT_UNDEFINED ||
        source.layout == VK_IMAGE_LAYOUT_PREINITIALIZED) {
        prosper::gpu::release_live_render_target_image(r.gpu_addr);
        image.standalone_seed_decision = "volume-image-mismatch";
        return false;
    }
    image.standalone_seed = source;
    image.standalone_seed_decision = "admitted-volume";
    return true;
}

}   // namespace prosper::frontend
