// Writes the volumes the renderer claims back to guest memory for a consumer that needs their bytes
// (#4625): a compute binding, or a draw that samples memory the volume's owner has since reused.
#pragma once

#include "shared/live/claimed_volume_image.hpp"
#include "shared/live/live_renderer_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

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

using SubmissionBatch = prosper::test::BackendSubmissionBatch;

// Submits what `batch` holds and waits for it. False: something did not complete.
inline bool complete_batch(SubmissionBatch* batch) {
    if (!batch || !batch->pending()) return true;
    const prosper::test::BackendPersistentResourceGuard guard;
    const auto& ctx = prosper::test::render_vk_ctx();
    if (!ctx.ok || prosper::test::backend_has_unproven_submission()) return false;
    const auto result = batch->submit_and_wait(ctx.dev, ctx.queue, false);
    return result.submit_result == VK_SUCCESS && result.wait_result == VK_SUCCESS;
}

// `batch`: recorded work that is not submitted yet. The volume may have been drawn by it.
inline prosper::gpu::VolumePublication publish_claimed_volume(const RttCache& cache, uint64_t base,
                                                              RttSurf& surface,
                                                              ClaimedVolume& volume,
                                                              SubmissionBatch* batch) {
    volume = claimed_volume(cache, base, surface, &surface.volume_superseded);
    volume.source.overlapping_alias |=
        surface.volume_superseded.has_unsized_target() || newer_depth_target_in(base, surface);
    const bool current = surface.gpu_valid && surface.volume_depth;
    const OverwrittenVolumeImage image =
        current ? volume_image_of(surface) : surface.overwritten_volume;
    auto parts = surface.volume_superseded.remaining(base, surface.volume_guest_bytes);
    if (!current && image.pages) parts = prosper::gpu::unchanged_volume_parts(*image.pages, parts);
    const auto result = prosper::gpu::publish_volume_to_guest(
        volume.source,
        [&](std::vector<uint8_t>& linear) {
            std::string error;
            return complete_batch(batch) &&
                   prosper::test::readback_persistent_color_target(
                       base, image.w, image.h, static_cast<VkFormat>(image.format), linear, error,
                       image.depth, nullptr, /*require_valid=*/current);
        },
        reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(base)), &parts);
    // Guest memory now holds every slice. The queued notification erases this entry and invalidates
    // the retained image at the next drain.
    if (result == prosper::gpu::VolumePublication::Published) release_volume_claim(surface);
    return result;
}

// Publishes every claimed volume that keeps `reader` from the bytes [addr, addr + bytes). The caller
// has drained the guest writes before this and drains the publication's own after it.
inline prosper::gpu::VolumePublication
publish_claimed_volumes(RttCache& cache, uint64_t addr, uint64_t bytes,
                        const RendererImageReader& reader = {}, SubmissionBatch* batch = nullptr) {
    using prosper::gpu::VolumePublication;
    std::vector<uint64_t> bases;
    any_volume_target(cache, [&](uint64_t base, const RttSurf& surface) {
        if (unpublished_volume_blocks_read(base, surface, addr, bytes, reader))
            bases.push_back(base);
        return false;
    });
    if (bases.empty()) return VolumePublication::NothingToPublish;
    for (const uint64_t base : bases) {
        RttSurf& surface = cache[base];
        const uint64_t claimed_bytes = surface.volume_guest_bytes;
        const bool overwritten = !surface.gpu_valid || !surface.volume_depth;
        ClaimedVolume volume;
        const VolumePublication result =
            publish_claimed_volume(cache, base, surface, volume, batch);
        // Once per volume and outcome, so that a refusal is seen however many publications precede it.
        static std::set<std::pair<uint64_t, VolumePublication>> logged;
        if (logged.size() < 64u && logged.emplace(base, result).second)
            std::fprintf(stderr,
                         "[render-volume] publish target=0x%llx bytes=%llu %ux%ux%u%s tile=%u "
                         "alias=0x%llx+%llu result=%s\n",
                         static_cast<unsigned long long>(base),
                         static_cast<unsigned long long>(claimed_bytes), volume.source.image_width,
                         volume.source.image_height, volume.source.image_depth,
                         overwritten ? " (partly overwritten)" : "", volume.source.layout.tile_mode,
                         static_cast<unsigned long long>(volume.alias),
                         static_cast<unsigned long long>(volume.alias_bytes),
                         prosper::gpu::volume_publication_name(result));
        if (result != VolumePublication::Published) return result;
    }
    return VolumePublication::Published;
}

// The same for a draw, in the middle of building its resources. True: no volume owns the bytes any
// more. False also while queued writes wait that a drain here would apply out of turn.
inline bool publish_volumes_for_draw(RttCache& cache, bool invalidate_ds, uint64_t addr,
                                     uint64_t bytes, const RendererImageReader& reader,
                                     SubmissionBatch* batch) {
    {
        auto& pending = pending_guest_gpu_writes();
        const std::lock_guard<std::mutex> lock(pending.mutex);
        if (!pending.ranges.empty() || pending.overflowed) return false;
    }
    const auto result = publish_claimed_volumes(cache, addr, bytes, reader, batch);
    // Also after a refusal: an earlier volume of the same range may have been published.
    drain_guest_gpu_writes(cache, invalidate_ds);
    return result == prosper::gpu::VolumePublication::Published ||
           result == prosper::gpu::VolumePublication::NothingToPublish;
}

// Whether a volume based elsewhere keeps `texture` from its bytes even after a publication. The draw is
// then dropped, and this says so. May invalidate iterators into `cache`.
inline bool volume_drops_draw(RttCache& cache, bool invalidate_ds, uint64_t addr, uint64_t bytes,
                              const RendererImageReader& reader,
                              const prosper::gpu::ShaderResource& texture, SubmissionBatch* batch) {
    uint64_t owner = 0;
    const auto blocked = [&] {
        return any_volume_target(cache, [&](uint64_t base, const RttSurf& surface) {
            owner = base;
            return base != addr &&
                   unpublished_volume_blocks_read(base, surface, addr, bytes, reader);
        });
    };
    if (!blocked()) return false;
    publish_volumes_for_draw(cache, invalidate_ds, addr, bytes, reader, batch);
    if (!blocked()) return false;
    report_volume_sample_drop("interior-alias", addr, bytes, owner, [&] {
        return " view=" + std::to_string(reader.w) + "x" + std::to_string(reader.h) + "/format" +
               std::to_string(static_cast<int>(texture.format)) +
               describe_renderer_images_at(cache, addr,
                                           cache.at(owner).volume_claim_depth_generation);
    });
    return true;
}

}   // namespace prosper::frontend
