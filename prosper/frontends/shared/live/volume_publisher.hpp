// Writes the volumes the renderer claims back to guest memory for a consumer that needs their bytes
// (#4625): a compute binding, or a draw that samples memory the volume's owner has since reused.
#pragma once

#include "host/memory/gpu_completion.hpp"
#include "shared/live/claimed_volume_image.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer_internal.hpp"
#include "shared/live/renderer_cpu_copies.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace prosper::frontend {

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
    VolumeSupersededRanges later = surface.volume_superseded.for_publication();
    volume = claimed_volume(cache, base, surface, &later);
    const bool current = surface.gpu_valid && surface.volume_depth;
    const OverwrittenVolumeImage image =
        current ? volume_image_of(surface) : surface.overwritten_volume;
    for (const auto& [plane, bytes] : volume.depth_planes) later.add(plane, bytes);
    // A write over the metadata of a later target would cost it its image.
    for (const auto& [target, other] : cache)
        if (later.holds_target(target))
            later.add(other.dcc_metadata_addr, other.dcc_metadata_bytes);
    auto parts = later.remaining(base, surface.volume_guest_bytes);
    if (!current && image.pages) parts = prosper::gpu::unchanged_volume_parts(*image.pages, parts);
    if (surface.volume_guest_pages) parts = surface.volume_guest_pages->still_the_volumes(parts);
    volume.published_bytes = 0;
    for (const auto& [address, bytes] : parts) volume.published_bytes += bytes;
    const auto started = std::chrono::steady_clock::now();
    bool by_gpu = false;
    const auto store_on_gpu = [&](const prosper::gpu::VolumeParts& wanted,
                                  const std::function<void()>& open_pages) {
        auto* const target = prosper::test::find_persistent_color_target(
            base, image.w, image.h, static_cast<VkFormat>(image.format), /*require_valid=*/current,
            image.depth);
        if (!target || !target->image || target->layout == VK_IMAGE_LAYOUT_UNDEFINED ||
            color_texel_bytes(static_cast<VkFormat>(image.format)) !=
                volume.source.layout.bytes_per_texel ||
            !prosper::gpu::numbered_graphics_may_run_on() || !complete_batch(batch))
            return false;
        by_gpu =
            store_volume_in_guest_memory(target->image, target->layout, volume.source.layout, base,
                                         volume.source.claimed_bytes, wanted, open_pages);
        if (by_gpu) target->last_use = ++prosper::test::persistent_color_target_generation();
        return by_gpu;
    };
    const auto result = prosper::gpu::publish_volume_to_guest(
        volume.source,
        [&](std::vector<uint8_t>& linear) {
            std::string error;
            return complete_batch(batch) &&
                   prosper::test::readback_persistent_color_target(
                       base, image.w, image.h, static_cast<VkFormat>(image.format), linear, error,
                       image.depth, nullptr, /*require_valid=*/current);
        },
        reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(base)), &parts, store_on_gpu);
    // Guest memory now holds every slice. The queued notification erases this entry and invalidates
    // the retained image at the next drain.
    if (result == prosper::gpu::VolumePublication::Published) {
        release_volume_claim(surface);
        if (!by_gpu)
            note_volume_cpu_copy(base, image.w, image.h, image.depth, volume.published_bytes,
                                 std::chrono::steady_clock::now() - started);
    }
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
        const bool unsized = surface.volume_superseded.has_unsized_target();
        ClaimedVolume volume;
        const VolumePublication result =
            publish_claimed_volume(cache, base, surface, volume, batch);
        // Once per volume and outcome (all of it, or a part), so that a refusal is seen however many publications precede it.
        static std::set<std::tuple<uint64_t, VolumePublication, bool>> logged;
        if (logged.size() < 64u &&
            logged.emplace(base, result, volume.published_bytes < claimed_bytes).second)
            std::fprintf(
                stderr,
                "[render-volume] publish target=0x%llx bytes=%llu of %llu %ux%ux%u%s tile=%u "
                "alias=0x%llx+%llu depth-planes-in-it=%zu later-target-of-unknown-size=%d "
                "result=%s\n",
                static_cast<unsigned long long>(base),
                static_cast<unsigned long long>(volume.published_bytes),
                static_cast<unsigned long long>(claimed_bytes), volume.source.image_width,
                volume.source.image_height, volume.source.image_depth,
                overwritten ? " (partly overwritten)" : "", volume.source.layout.tile_mode,
                static_cast<unsigned long long>(volume.alias),
                static_cast<unsigned long long>(volume.alias_bytes), volume.depth_planes.size(),
                unsized ? 1 : 0, prosper::gpu::volume_publication_name(result));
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

// Whether a texture that the image at a claimed volume's own address cannot serve may be read from
// guest memory once the volume is published. A newer 2D target there has to have
// lost its image to memory already: like one without a claim, it is then read as memory has it.
inline bool published_volume_serves_address(const RttSurf& surface) {
    return surface.volume_guest_bytes && (surface.volume_depth || surface.written_back);
}

// Whether a volume based elsewhere keeps `texture` from its bytes even after a publication. The draw is
// then dropped, and this says so. May invalidate iterators into `cache`.
inline bool volume_drops_draw(RttCache& cache, bool invalidate_ds, uint64_t addr, uint64_t bytes,
                              const RendererImageReader& reader,
                              const prosper::gpu::ShaderResource& texture, SubmissionBatch* batch) {
    static thread_local RangesWithoutVolume elsewhere;
    if (elsewhere.has(addr, bytes, g_volume_targets, prosper_renderer_tracked_mapping_generation()))
        return false;
    if (!any_volume_target(cache, [&](uint64_t base, const RttSurf& surface) {
            return unpublished_volume_may_overlap(base, surface.volume_guest_bytes, surface, addr,
                                                  bytes);
        })) {
        // Without the index nothing notices a volume that went away and came back.
        if (volume_targets_are_indexed()) elsewhere.add(addr, bytes);
        return false;
    }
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
