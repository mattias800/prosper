// A compute dispatch that uses a volume the renderer drew last (#4652). One it samples is the
// renderer's image itself; one it writes starts as a GPU copy of that image. The alternative is a
// publication: a readback with a CPU wait, tiling into guest memory, and an upload of the same bytes.
//
// The renderer keeps its claim, so guest memory stays marked as stale. A sampling dispatch changes
// nothing; a writing one covers the same guest footprint completely with its own writeback, and if it
// fails, everything is as it was.
#pragma once

#include "diagnostics/env_cache.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/renderer_volume_publication.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_compute_bound_resources.hpp"
#include "shared/live/live_target_format.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <limits>

namespace prosper::frontend {

// Why a dispatch needs the texels an image had. Null when it writes every one and reads none.
inline const char* full_overwrite_gap(const prosper::gpu::ComputeItem& item, bool storage,
                                      const prosper::gpu::SpirvDescriptorBinding& declared,
                                      uint32_t binding) {
    if (!storage || !declared.writable || declared.readable || declared.atomic_access)
        return "the program can read the image";
    return prosper::gpu::compute_item_full_image_store_gap(item, binding);
}

// The image sees a target's memory as other texels and uses guest memory (target_memory_reuse.hpp).
inline bool takes_target_memory(const prosper::gpu::ComputeItem& item,
                                const prosper::gpu::ShaderResource& image, bool storage,
                                const prosper::gpu::SpirvDescriptorBinding& declared) {
    const bool reads = full_overwrite_gap(item, storage, declared, image.binding) != nullptr;
    return prosper::gpu::view_takes_memory_of_renderer_target(image, reads);
}

// The whole of one tiled volume with one level, and a program that declares a volume.
inline bool claimed_volume_shape(const BoundImage& image, const prosper::gpu::ShaderResource& r,
                                 const prosper::gpu::SpirvDescriptorBinding& declared) {
    return r.img_dim == 2 && r.depth > 1 && image.texel_depth == r.depth &&
           image.array_layers == 1 && declared.image_dim == 2u && !declared.image_arrayed &&
           !declared.image_multisampled && r.tile_mode && r.sample_count == 1 && !r.host_data &&
           !r.in_mip_tail && !r.mip_chain_max_level && !r.layer_mip_offset_bytes &&
           !r.layer_stride_bytes && !r.linear_row_pitch_bytes &&
           prosper::gpu::shader_resource_compute_mip_chain_levels(r) == 1;
}

// Written as native texels: the only binding whose writeback replaces every byte the renderer may
// claim.
inline bool volume_seed_shape(const BoundImage& image, const prosper::gpu::ShaderResource& r,
                              const prosper::gpu::SpirvDescriptorBinding& declared) {
    return image.storage && image.storage_writeback && !image.storage_write_mask &&
           (image.native_float_storage || image.native_uint_storage) &&
           claimed_volume_shape(image, r, declared);
}

// The renderer's image of the volume `r`, pinned. On false nothing is held.
inline bool pin_claimed_volume(const prosper::gpu::ShaderResource& r, VkDevice device,
                               prosper::gpu::LiveTargetImageImport& source, const char*& decision) {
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
    const bool available =
        prosper::gpu::import_live_render_target_image(r.gpu_addr, request, source);
    decision = prosper::gpu::live_target_import_refusal_name(source.refusal);
    if (!available) return false;
    if (source.device == static_cast<void*>(device) && !source.component_order_bgra &&
        source.layout != VK_IMAGE_LAYOUT_UNDEFINED &&
        source.layout != VK_IMAGE_LAYOUT_PREINITIALIZED)
        return true;
    prosper::gpu::release_live_render_target_image(r.gpu_addr, source.image);
    decision = "volume-image-mismatch";
    return false;
}

// Takes the renderer's image as `image`'s seed. On false nothing is held and the caller publishes.
inline bool seed_from_claimed_volume(BoundImage& image, const prosper::gpu::ShaderResource& r,
                                     const prosper::gpu::SpirvDescriptorBinding& declared,
                                     VkFormat storage_format, VkDevice device) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    if (PROSPER_ENV_ON("PROSPER_NO_VOLUME_SEED") || !volume_seed_shape(image, r, declared))
        return false;
    prosper::gpu::LiveTargetImageImport source;
    if (!pin_claimed_volume(r, device, source, image.standalone_seed_decision)) return false;
    if (!source.transfer_src || source.native_format != static_cast<uint32_t>(storage_format)) {
        prosper::gpu::release_live_render_target_image(r.gpu_addr, source.image);
        image.standalone_seed_decision = "volume-image-mismatch";
        return false;
    }
    image.standalone_seed = source;
    image.standalone_seed_decision = "admitted-volume";
    return true;
}

// Binds the renderer's image itself where the program samples it. On false nothing is held and the
// caller publishes.
inline bool bind_claimed_volume(BoundImage& image, const prosper::gpu::ShaderResource& r,
                                const prosper::gpu::SpirvDescriptorBinding& declared,
                                VkDevice device) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    if (PROSPER_ENV_ON("PROSPER_NO_VOLUME_SEED") || image.storage || r.srgb || r.depth_compare ||
        !claimed_volume_shape(image, r, declared))
        return false;
    prosper::gpu::LiveTargetImageImport source;
    if (!pin_claimed_volume(r, device, source, image.sampled_import_decision)) return false;
    if (source.width != r.width || source.height != r.height ||
        source.native_format != static_cast<uint32_t>(live_target_pixel_format_vk(source.format)) ||
        !direct_sampled_rtt_compatible(r.format, r.num_components ? r.num_components : 1u,
                                       source.format, false)) {
        prosper::gpu::release_live_render_target_image(r.gpu_addr, source.image);
        image.sampled_import_decision = "volume-image-mismatch";
        return false;
    }
    image.imported = true;
    image.imported_pixel_format = source.format;
    image.imported_addr = r.gpu_addr;
    image.imported_width = source.width;
    image.imported_height = source.height;
    image.imported_saved_layout = source.layout;
    image.image = static_cast<VkImage>(source.image);
    return true;
}

}   // namespace prosper::frontend
