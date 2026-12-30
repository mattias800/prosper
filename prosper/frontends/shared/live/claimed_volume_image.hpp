// The renderer's side of handing out a volume it drew and still claims (#4625, #4652): what a
// publication reads back, and when compute may copy the image itself instead.
#pragma once

#include "shared/live/live_renderer_internal.hpp"
#include "shared/live/live_target_format.hpp"
#include "shared/rtt/volume_publication_source.hpp"

#include <algorithm>
#include <cstdint>
#include <tuple>

namespace prosper::frontend {

// The planes and metadata, as {address, bytes}, of the depth targets written after the claim that
// reach into the footprint.
inline prosper::gpu::VolumeParts newer_depth_planes_in(uint64_t base, const RttSurf& surface) {
    namespace backend = prosper::test;
    prosper::gpu::VolumeParts planes;
    for (const auto& [key, image] : backend::persistent_ds_cache()) {
        if (!image.depth_valid || image.last_depth_write <= surface.volume_claim_depth_generation)
            continue;
        const auto add = [&](uint64_t plane, uint64_t bytes) {
            if (plane && live_rtt_ranges_overlap(plane, bytes, base, surface.volume_guest_bytes))
                planes.emplace_back(plane, bytes);
        };
        const uint64_t slices = uint64_t{std::max(key.slice, image.programmed_slice_max)} + 1u;
        const uint64_t stride = backend::ds_layer_stride_for(
            backend::ds_stride_identity_base(key.dr, key.dw), key.w, key.h);
        const auto plane_bytes = [&](uint32_t texel_bytes) {
            return slices * std::max(stride, prosper::gpu::padded_64k_surface_bytes(key.w, key.h,
                                                                                    texel_bytes) *
                                                 image.guest_depth_samples);
        };
        const uint64_t depth =
            plane_bytes(image.guest_depth_texel_bytes ? image.guest_depth_texel_bytes : 4u);
        const uint64_t stencil = plane_bytes(1);
        add(key.dr, depth);
        if (key.dw != key.dr) add(key.dw, depth);
        add(key.sr, stencil);
        if (key.sw != key.sr) add(key.sw, stencil);
        add(key.htile, backend::ds_htile_bytes(key));
    }
    return planes;
}

struct ClaimedVolume {
    prosper::gpu::VolumePublicationSource source;
    uint64_t alias = 0, alias_bytes = 0;   // another surface that may share the footprint
    prosper::gpu::VolumeParts depth_planes;   // of depth targets written later
    uint64_t published_bytes = 0;   // what a publication leaves of source.claimed_bytes
};

// `superseded`: leave out the surfaces inside what later writes took over (volume_publication_alias).
// The caller then also leaves out `depth_planes`.
inline ClaimedVolume claimed_volume(const RttCache& cache, uint64_t base, const RttSurf& surface,
                                    const VolumeSupersededRanges* superseded = nullptr) {
    ClaimedVolume volume;
    volume.source = volume_publication_source(base, surface);
    std::tie(volume.alias, volume.alias_bytes) = volume_publication_alias(
        cache, base, surface.volume_guest_bytes,
        [](const RttSurf& other) { return cpu_rtt_guest_write_bytes(other, nullptr); },
        [&](uint64_t other, uint64_t other_bytes, uint64_t, uint64_t) {
            if (unpublished_volume_may_overlap(other, other_bytes, cache.at(other), base,
                                               surface.volume_guest_bytes)) {
                const auto shared =
                    cache.at(other).volume_memory.shared_with(surface.volume_memory);
                return !shared || !shared->empty() ||
                       live_rtt_ranges_overlap(other, other_bytes, base,
                                               surface.volume_guest_bytes);
            }
            return false;
        },
        superseded);
    volume.depth_planes = newer_depth_planes_in(base, surface);
    volume.source.overlapping_alias =
        volume.alias != 0 ||
        (superseded ? *superseded : surface.volume_superseded).has_unsized_target() ||
        (!superseded && !volume.depth_planes.empty());
    return volume;
}

// Fills `import` with the image of the volume claimed at `base`, or names why not. The claim stays:
// guest memory is stale until the consumer has rewritten the whole footprint, and that write
// releases it like any other complete guest write. The caller pins the image.
inline bool find_claimed_volume_image(const RttCache& cache, uint64_t base,
                                      const prosper::gpu::LiveTargetImageRequest& request,
                                      prosper::gpu::LiveTargetImageImport& import) {
    using Refusal = prosper::gpu::LiveTargetImageImport::Refusal;
    const auto refuse = [&](Refusal why) {
        import.refusal = why;
        return false;
    };
    const auto entry = cache.find(base);
    if (entry == cache.end() || !entry->second.volume_guest_bytes)
        return refuse(Refusal::NoRttEntry);
    const RttSurf& surface = entry->second;
    const prosper::gpu::VolumeGuestLayout wanted{request.width, request.height,
                                                 request.volume_depth, request.volume_tile_mode,
                                                 request.volume_texel_bytes};
    if (surface.volume_layout != wanted || surface.volume_guest_bytes != request.volume_guest_bytes)
        return refuse(Refusal::ExtentMismatch);
    // An image that outlived a write into the footprint can be published in part, not handed out.
    if (!surface.gpu_valid || !surface.volume_depth) return refuse(Refusal::NoAuthority);
    // The same proof a publication needs: every slice is in this image, in the guest's own format.
    if (prosper::gpu::plan_volume_publication(claimed_volume(cache, base, surface).source) !=
        prosper::gpu::VolumePublication::Published)
        return refuse(Refusal::NoAuthority);
    const VkFormat format = prosper::test::backend_color_format(surface.format);
    if (!live_target_readable_format(surface.guest_format, format, import.format) ||
        live_target_component_order_bgra(surface.guest_format, format))
        return refuse(Refusal::UnmappedFormat);
    const prosper::test::RenderVkCtx& ctx = prosper::test::render_vk_ctx();
    if (!ctx.ok) return refuse(Refusal::NoRenderContext);
    prosper::test::PersistentColorTargetImage* target = prosper::test::find_persistent_color_target(
        base, surface.w, surface.h, format, true, surface.volume_depth);
    if (!target || !target->image || target->layout == VK_IMAGE_LAYOUT_UNDEFINED)
        return refuse(Refusal::NoPersistentImage);
    target->last_use = ++prosper::test::persistent_color_target_generation();
    import.width = surface.w;
    import.height = surface.h;
    import.native_format = static_cast<uint32_t>(format);
    import.image = target->image;
    import.device = ctx.dev;
    import.layout = static_cast<uint32_t>(target->layout);
    import.transfer_src = true;
    return true;
}

}   // namespace prosper::frontend
