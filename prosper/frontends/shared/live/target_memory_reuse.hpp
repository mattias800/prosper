#pragma once
// A game puts the images of a frame that do not live at the same time into the same memory. A compute
// program then sees the memory of a render target as an image with other texels: 007 First Light stores
// half floats where an R32F target was. Texel by texel the two have nothing in common, so the
// program takes guest memory, which first gets the bytes of the target.
#include "gpu/execute/renderer_volume_publication.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/layer_writeback.hpp"
#include "shared/live/live_target_format.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

namespace prosper::frontend {

// Whether texel (x, y) of `view` is made of other bytes than texel (x, y) of the target.
inline bool views_other_texels(const RttSurf& surface, const prosper::gpu::ShaderResource& view) {
    using prosper::gpu::DataFormat;
    const uint32_t bytes = guest_view_texel_bytes(view.format, view.num_components);
    if (!bytes) return false;
    if (bytes != surface.guest_layout.bytes_per_texel) return true;
    // The same bytes, but there is no conversion to or from a packed float.
    prosper::gpu::LiveTargetPixelFormat held{};
    if (view.format != DataFormat::Float10_11_11 ||
        !live_target_readable_format(surface.guest_format, host_format(surface), held))
        return false;
    const auto* row = prosper::gpu::color_target_format(held);
    return row && (row->view == DataFormat::Float32 || row->view == DataFormat::Float16);
}

inline void report_memory_reuse(uint64_t base, const RttSurf& surface,
                                const prosper::gpu::ShaderResource& view, const char* what) {
    static std::set<uint64_t> reported;
    if (reported.size() >= 64u || !reported.insert(base).second) return;
    std::fprintf(stderr,
                 "[target-reuse] the memory of target 0x%llx %ux%u (%u bytes a texel) is a %ux%u "
                 "image of %u bytes a texel for a compute program: %s\n",
                 static_cast<unsigned long long>(base), surface.w, surface.h,
                 surface.guest_layout.bytes_per_texel, view.width, view.height,
                 guest_view_texel_bytes(view.format, view.num_components), what);
}

// The targets in the memory of `view` that memory does not have yet, oldest first. Without a watch
// nobody knows what the game has put there since. What it drew in an earlier frame is then not what it
// reads as something else now.
struct TargetInTheWay {
    uint64_t base = 0;
    RttSurf* surface = nullptr;
    LayerBytes range;
};
inline std::vector<TargetInTheWay> targets_in_memory_of(RttCache& cache, uint64_t begin,
                                                        uint64_t bytes) {
    std::vector<TargetInTheWay> found;
    for (auto& [base, surface] : cache) {
        if (!surface.drawn || surface.volume_depth) continue;
        const LayerBytes range = layer_guest_bytes(surface.guest_layout);
        if (!range.bytes || !live_rtt_ranges_overlap(range.begin, range.bytes, begin, bytes))
            continue;
        const DrawnTarget& drawn = *surface.drawn;
        if (drawn.since_drawn ? drawn.overwritten_by_game()
                              : prosper::gpu::present_count() - drawn.present > 1u)
            continue;
        found.push_back({base, &surface, range});
    }
    std::ranges::sort(found, {}, [](const TargetInTheWay& t) { return t.surface->drawn->number; });
    // One that a later one covers has no bytes left.
    std::vector<TargetInTheWay> left;
    for (size_t i = 0; i < found.size(); ++i) {
        const LayerBytes& range = found[i].range;
        if (std::none_of(found.begin() + static_cast<std::ptrdiff_t>(i) + 1, found.end(),
                         [&](const TargetInTheWay& later) {
                             return later.range.begin <= range.begin &&
                                    later.range.begin + later.range.bytes >=
                                        range.begin + range.bytes;
                         }))
            left.push_back(found[i]);
    }
    return left;
}

// Writes them in the order they were drawn. Null, or why memory is not what the game would find there.
inline const char* write_back_in_order(RttCache& cache, std::vector<TargetInTheWay>& targets) {
    std::vector<LayerBytes> written;
    for (TargetInTheWay& target : targets) {
        RttSurf& surface = *target.surface;
        const bool lost = std::ranges::any_of(written, [&](const LayerBytes& range) {
            return live_rtt_ranges_overlap(range.begin, range.bytes, target.range.begin,
                                           target.range.bytes);
        });
        if (lost) surface.written_back = false;   // an older one was just written over it
        if (surface.written_back) continue;
        if (!may_be_written_back(surface)) return "the renderer has no content of it";
        if (guest_write_is_queued(target.range)) return "a write there is still queued";
        if (any_volume_target(cache, [&](uint64_t volume, const RttSurf& owner) {
                return unpublished_volume_blocks_read(volume, owner, target.range.begin,
                                                      target.range.bytes);
            }))
            return "a 3D target holds these bytes";
        if (const char* why_not =
                write_back_layer(cache, target.base, surface, target.range, nullptr))
            return why_not;
        written.push_back(target.range);
    }
    if (!written.empty())
        guest_gpu_write_drain_epoch().fetch_add(1, std::memory_order_relaxed);
    return nullptr;
}

// True when `view` has to take guest memory and may: it sees the memory of a target as other texels, and
// memory has what the game would find there. `reads` is false for a program that stores all of it.
inline bool view_takes_memory_of_target(RttCache& cache, const prosper::gpu::ShaderResource& view,
                                        bool reads) {
    const auto entry = cache.find(view.gpu_addr);
    if (entry == cache.end() || view.host_data || view.in_mip_tail) return false;
    RttSurf& surface = entry->second;
    const prosper::gpu::TargetGuestLayout& layout = surface.guest_layout;
    if (!surface.drawn || surface.volume_depth || layout.one_of_several || layout.in_tail ||
        layout.block != entry->first || !views_other_texels(surface, view))
        return false;
    const LayerBytes range = layer_guest_bytes(layout);
    const uint64_t bytes = prosper::gpu::gpu_capture_resource_footprint(view);
    if (!range.bytes || !bytes) return false;
    if (!reads && bytes >= range.bytes) {
        report_memory_reuse(entry->first, surface, view, "it stores every texel");
        return true;
    }
    // Metadata that calls the old target compressed would hide the bytes.
    if (view.compression_enabled) return false;
    std::vector<TargetInTheWay> targets = targets_in_memory_of(cache, view.gpu_addr, bytes);
    const char* const why_not = write_back_in_order(cache, targets);
    report_memory_reuse(entry->first, surface, view,
                        why_not           ? why_not
                        : targets.empty() ? "drawn too long ago, memory stays as it is"
                                          : "its bytes went to guest memory");
    return !why_not;
}

}   // namespace prosper::frontend
