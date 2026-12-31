// What the live renderer hands to publish_volume_to_guest for one claimed volume (#4625), kept
// separate from the renderer so the claim, alias and release rules are testable without a device.
// `Surface` is the renderer's RTT cache entry; the tests use a stand-in with the same fields.
#pragma once

#include "gpu/execute/renderer_volume_publication.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "shared/rtt/rtt_authority.hpp"
#include "shared/rtt/volume_superseded_ranges.hpp"

#include <cstdint>
#include <memory>
#include <utility>

namespace prosper::frontend {

// The retained image of a volume whose claim outlived it: a later write took over part of the bytes, so
// nothing may sample or draw into the image any more, but a publication can still take the rest from it.
struct OverwrittenVolumeImage {
    uint32_t w = 0, h = 0, depth = 0;   // depth 0: none
    int format = 0;   // the image's VkFormat
    bool exact = false;   // it holds the guest's own representation
    std::shared_ptr<const prosper::gpu::VolumePageSamples>
        pages;   // the guest bytes at that time, if no tracker has them
};

template <class Surface>
OverwrittenVolumeImage volume_image_of(const Surface& surface) {
    return {surface.w,
            surface.h,
            surface.volume_depth,
            static_cast<int>(surface.format),
            surface.guest_format == surface.format,
            nullptr};
}

template <class Surface>
prosper::gpu::VolumePublicationSource volume_publication_source(uint64_t base,
                                                                const Surface& surface) {
    prosper::gpu::VolumePublicationSource source;
    source.base = base;
    source.claimed_bytes = surface.volume_guest_bytes;
    source.footprint_proven = surface.volume_footprint_proven;
    // A later 2D pass at the base leaves the claim with a 2D image, which cannot supply the volume's
    // slices, and a later write into the footprint leaves it with none. What the volume's own image
    // held before that is still right for the bytes nobody wrote since.
    const OverwrittenVolumeImage image = surface.gpu_valid && surface.volume_depth
                                             ? volume_image_of(surface)
                                             : surface.overwritten_volume;
    source.renderer_image_valid = image.depth != 0;
    source.image_width = image.w;
    source.image_height = image.h;
    source.image_depth = image.depth;
    source.layout = surface.volume_layout;
    source.exact_representation = image.exact;
    return source;
}

// Call before a write invalidates or replaces the image of `surface`. `unrecorded`: null when the
// write's bytes are in volume_superseded, else what wrote. Without them the image cannot be told from
// newer data.
template <class Surface>
void keep_overwritten_volume(uint64_t base, Surface& surface, const char* unrecorded) {
    if (unrecorded || !surface.volume_guest_bytes) {
        const bool lost =
            surface.volume_guest_bytes &&
            (surface.overwritten_volume.depth || (surface.gpu_valid && surface.volume_depth));
        surface.overwritten_volume = {};
        if (lost) prosper::gpu::note_volume_lost(base, unrecorded);
    } else if (surface.gpu_valid && surface.volume_depth) {
        surface.overwritten_volume = {};
        const auto plan =
            prosper::gpu::plan_volume_publication(volume_publication_source(base, surface));
        if (plan != prosper::gpu::VolumePublication::Published)
            return prosper::gpu::note_volume_lost(base,
                                                  prosper::gpu::volume_publication_name(plan));
        // The tracker of the claim knows what the game wrote since the volume was rendered. It sees no
        // write of the GPU, so results kept for these bytes arrive by CPU.
        std::shared_ptr<const prosper::gpu::VolumePageSamples> pages;
        if (surface.volume_guest_pages && surface.volume_guest_pages->knows()) {
            prosper::host::bring_guest_bytes_home(base, surface.volume_guest_bytes,
                                                  prosper::host::GuestResultReader::Graphics);
        } else {
            pages = prosper::gpu::sample_volume_pages(base, surface.volume_guest_bytes);
            if (!pages) return prosper::gpu::note_volume_lost(base, "guest-unmapped");
        }
        surface.overwritten_volume = volume_image_of(surface);
        surface.overwritten_volume.pages = std::move(pages);
    }
}

// The first other entry that may overlap the claimed footprint, as {base, bytes}, or {0, 0}. The
// rule is the guest-write drain's own: an entry holding a volume claim by physical topology as well
// as address (`volume_may_overlap`), any other surface by address alone. Asking topology of a plain
// 2D surface is wrong in the refusing direction: an unproven topology answers "may overlap", which
// refused Kena's volume over an unrelated 3200x1800 target in the first live run.
// `superseded`: what later writes took over. A surface inside it is newer than the volume and is left
// alone by a publication of the rest. One that is not named as a target is older: the
// volume was drawn over its bytes, so it loses nothing. That holds because a target of unknown size is
// named as well, with the bound `surface_bytes` gives it (note_2d_target_over_volumes).
template <class Cache, class SurfaceBytes, class VolumeMayOverlap>
std::pair<uint64_t, uint64_t>
volume_publication_alias(const Cache& cache, uint64_t base, uint64_t claimed_bytes,
                         SurfaceBytes&& surface_bytes, VolumeMayOverlap&& volume_may_overlap,
                         const VolumeSupersededRanges* superseded = nullptr) {
    for (const auto& [other, other_surface] : cache) {
        if (other == base) continue;
        const uint64_t other_bytes = surface_bytes(other_surface);
        const bool overlaps =
            other_surface.volume_guest_bytes
                ? volume_may_overlap(other, other_surface.volume_guest_bytes, base, claimed_bytes)
                : live_rtt_ranges_overlap(other, other_bytes, base, claimed_bytes);
        if (!overlaps) continue;
        if (superseded && live_rtt_ranges_overlap(other, other_bytes, base, claimed_bytes) &&
            (!superseded->holds_target(other) ||
             superseded->cover_shared(base, claimed_bytes, other, other_bytes)))
            continue;
        return {other, other_bytes};
    }
    return {0, 0};
}

// After a publication guest memory holds every slice; the entry no longer claims its footprint.
template <class Surface>
void release_volume_claim(Surface& surface) {
    surface.volume_guest_bytes = 0;
    surface.volume_footprint_proven = false;
    surface.volume_layout = {};
    surface.volume_superseded.clear();
    surface.overwritten_volume = {};
}

}   // namespace prosper::frontend
