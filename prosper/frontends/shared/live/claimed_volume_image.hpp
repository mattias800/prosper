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

// Whether a depth target written after the claim shares bytes with the footprint. Its tiled size is only
// bounded here (256 texels cover a 64 KiB block's edge), so its bytes cannot be left out of a
// publication.
inline bool newer_depth_target_in(uint64_t base, const RttSurf& surface) {
    const auto& cache = prosper::test::persistent_ds_cache();
    return std::ranges::any_of(cache, [&](const auto& entry) {
        const auto& key = entry.first;
        const auto padded = [](uint64_t extent) { return (extent + 255u) / 256u * 256u; };
        const uint64_t texels = padded(key.w) * padded(key.h);
        const auto shares = [&](uint64_t plane, uint64_t texel_bytes) {
            return plane && live_rtt_ranges_overlap(plane, texels * texel_bytes, base,
                                                    surface.volume_guest_bytes);
        };
        return (shares(key.dr, 4) || shares(key.dw, 4) || shares(key.sr, 1) || shares(key.sw, 1)) &&
               entry.second.depth_valid &&
               entry.second.last_depth_write > surface.volume_claim_depth_generation;
    });
}

struct ClaimedVolume {
    prosper::gpu::VolumePublicationSource source;
    uint64_t alias = 0, alias_bytes = 0;   // another surface that may share the footprint
};

// `superseded`: leave out the surfaces inside what later writes took over (volume_publication_alias).
inline ClaimedVolume claimed_volume(const RttCache& cache, uint64_t base, const RttSurf& surface,
                                    const VolumeSupersededRanges* superseded = nullptr) {
    ClaimedVolume volume;
    volume.source = volume_publication_source(base, surface);
    std::tie(volume.alias, volume.alias_bytes) = volume_publication_alias(
        cache, base, surface.volume_guest_bytes,
        [](const RttSurf& other) { return cpu_rtt_guest_write_bytes(other, nullptr); },
        unpublished_volume_may_overlap, superseded);
    volume.source.overlapping_alias = volume.alias != 0 ||
                                      surface.volume_superseded.has_unsized_target() ||
                                      newer_depth_target_in(base, surface);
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
