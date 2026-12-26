#pragma once
// Writes array slices, cube faces and mip levels that the renderer drew back to guest memory.
// The renderer keeps each as a 2D image of its own, at the address where its bytes start. A reader of
// exactly one is served that image. A reader of all six faces of a cube, or of a level inside the
// packed mip tail, takes guest memory, which does not have them: The Forgotten City's sky light read
// the colour its cube had been cleared to before the sky was drawn (#1890).
#include "gpu/execute/renderer_volume_publication.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "shared/live/folded_target_bits.hpp"
#include "shared/live/live_renderer_internal.hpp"
#include "shared/live/storage_dcc_plane.hpp"
#include "shared/live/volume_publisher.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace prosper::frontend {

struct LayerBytes {
    uint64_t begin = 0, bytes = 0;   // what a write touches; the whole block for a tail level
    bool operator==(const LayerBytes&) const = default;
};

inline LayerBytes layer_guest_bytes(const prosper::gpu::TargetGuestLayout& layout) {
    if (!layout.block || !layout.bytes_per_texel || !layout.width || !layout.height) return {};
    if (layout.in_tail)
        return {layout.block,
                layout.tile_mode == static_cast<uint32_t>(prosper::gpu::TileMode::Sw4KbS)
                    ? uint64_t{0x1000}
                    : uint64_t{0x10000}};
    return {layout.block,
            layout.tile_mode
                ? prosper::gpu::tiled_surface_bytes(layout.width, layout.height, layout.tile_mode,
                                                    0, layout.bytes_per_texel)
                : prosper::gpu::linear_sampled_surface_bytes(layout.width, layout.height,
                                                             layout.bytes_per_texel)};
}

// What the renderer knows about one such target since it was last drawn.
struct LayerTarget {
    uint64_t drawn = 0;   // the later draw has the larger number
    // Whether the game wrote to the memory after the draw. Only for a target with pages of its own.
    prosper::host::GuestWriteWatch since_drawn;
    LayerBytes watched;
};
// Targets that were ever given such a layout. An entry may have been replaced since.
inline std::map<uint64_t, LayerTarget> g_layer_targets;

// A pass, or a resolve, just replaced the content of the target at `base`.
inline void note_target_guest_layout(uint64_t base, RttSurf& surface,
                                     const prosper::gpu::TargetGuestLayout& layout) {
    surface.guest_layout = layout;
    if (!layout.block) {
        g_layer_targets.erase(base);
        return;
    }
    static uint64_t draws = 0;
    LayerTarget& target = g_layer_targets[base];
    target.drawn = ++draws;
    const LayerBytes range = layer_guest_bytes(layout);
    if (std::exchange(target.watched, range) != range) target.since_drawn = {};
    constexpr uint64_t kPageMask = 0xfffu;
    if (layout.in_tail || !range.bytes || ((range.begin | range.bytes) & kPageMask))
        target.since_drawn = {};
    else if (!target.since_drawn || !target.since_drawn.rearm()) {
        target.since_drawn = prosper::host::GuestWriteWatch::create(range.begin, range.bytes);
        // Pages that another watch already saw change join as changed; the draw is newer than that.
        if (target.since_drawn) (void)target.since_drawn.rearm();
    }
    // A watch that cannot be armed would call everything changed.
    if (target.since_drawn &&
        target.since_drawn.query() != prosper::host::GuestWriteWatchQuery::Unchanged)
        target.since_drawn = {};
}

// Null when it was written, else why not.
inline const char* write_back_layer(uint64_t base, RttSurf& surface, const LayerBytes& range,
                                    SubmissionBatch* batch) {
    const prosper::gpu::TargetGuestLayout& layout = surface.guest_layout;
    const VkFormat format = prosper::test::backend_color_format(surface.format);
    if (!layout.tile_mode) return "a linear array";
    if (surface.w != layout.width || surface.h != layout.height)
        return "the renderer keeps it at another size";
    if (!live_target_holds_guest_bits(surface.guest_format, format) ||
        live_target_component_order_bgra(surface.guest_format, format) ||
        color_texel_bytes(format) != layout.bytes_per_texel)
        return "the renderer keeps it in another form";
    // A watch keeps its pages read-only until a write is announced.
    prosper::host::guest_write_watch_notify_host_write(range.begin, range.bytes);
    if (range.bytes > UINT32_MAX ||
        !prosper::gpu::guest_writable(range.begin, static_cast<uint32_t>(range.bytes)))
        return "its guest memory cannot be written";
    const uint64_t linear_bytes = uint64_t{surface.w} * surface.h * layout.bytes_per_texel;
    if (surface.has_uniform_color) materialize_uniform_rtt(surface);
    std::vector<uint8_t> read;
    const uint8_t* texels = nullptr;
    if (surface.rgba && surface.rgba->size() == linear_bytes) {
        texels = surface.rgba->data();
    } else {
        std::string error;
        if (!complete_batch(batch) ||
            !prosper::test::readback_persistent_color_target(base, surface.w, surface.h, format,
                                                             read, error) ||
            read.size() != linear_bytes)
            return "its image could not be read";
        texels = read.data();
    }
    auto* guest = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(range.begin));
    // Sibling levels share the tail block and keep their bytes.
    if (layout.in_tail) {
        prosper::gpu::tile_surface_level(guest, range.bytes, texels, surface.w, surface.h,
                                         layout.tile_mode, layout.bytes_per_texel, layout.tail_x,
                                         layout.tail_y);
    } else {
        prosper::host::guest_write_watch_notify_host_overwrite(range.begin, range.bytes);
        prosper::gpu::tile_surface(guest, texels, surface.w, surface.h, layout.tile_mode, 0,
                                   layout.bytes_per_texel);
    }
    prosper::host::guest_write_watch_notify_host_write_done(range.begin, range.bytes);
    prosper::gpu::note_guest_bytes_replaced(range.begin, range.bytes);
    surface.written_back = true;
    return nullptr;
}

// Levels of one packed tail share its block without sharing bytes.
inline bool levels_of_one_tail(const RttSurf& a, const RttSurf& b) {
    return a.guest_layout.in_tail && b.guest_layout.in_tail &&
           a.guest_layout.block == b.guest_layout.block &&
           a.guest_layout.tile_mode == b.guest_layout.tile_mode &&
           a.guest_layout.bytes_per_texel == b.guest_layout.bytes_per_texel;
}

// Whether a layer drawn later lies over these bytes: games reuse the memory of transient targets.
inline bool drawn_over(const RttCache& cache, const RttSurf& surface, const LayerBytes& range,
                       uint64_t drawn) {
    return std::ranges::any_of(g_layer_targets, [&](const auto& entry) {
        if (entry.second.drawn <= drawn) return false;
        const auto later = cache.find(entry.first);
        if (later == cache.end()) return false;
        const LayerBytes other = layer_guest_bytes(later->second.guest_layout);
        return other.bytes &&
               live_rtt_ranges_overlap(other.begin, other.bytes, range.begin, range.bytes) &&
               !levels_of_one_tail(later->second, surface);
    });
}

// A guest write that is queued behind the draws being built, so the renderer has not applied it yet.
inline bool guest_write_is_queued(const LayerBytes& range) {
    auto& pending = pending_guest_gpu_writes();
    const std::lock_guard<std::mutex> lock(pending.mutex);
    return pending.overflowed || std::ranges::any_of(pending.ranges, [&](const auto& write) {
               return live_rtt_ranges_overlap(write.addr, write.size, range.begin, range.bytes);
           });
}

inline void report_layer(uint64_t base, const RttSurf& surface, const char* why_not) {
    static std::set<uint64_t> reported;
    if (reported.size() >= 64u || !reported.insert(base).second) return;
    std::fprintf(stderr,
                 "[render-layer] target 0x%llx %ux%u is one layer or level of a texture that a "
                 "program reads: %s%s\n",
                 static_cast<unsigned long long>(base), surface.w, surface.h,
                 why_not ? "NOT written back to guest memory, " : "written back to guest memory",
                 why_not ? why_not : "");
}

// Whether memory has what the target at `base` holds, or something newer.
inline bool layer_is_in_guest_memory(const RttCache& cache, uint64_t base) {
    const auto entry = cache.find(base);
    return entry != cache.end() && entry->second.guest_layout.block && entry->second.written_back;
}

// How many of the layers that `texture` reads memory has as the renderer drew them.
inline uint32_t layers_in_guest_memory(const RttCache& cache,
                                       const prosper::gpu::ShaderResource& texture,
                                       uint32_t layers) {
    const uint64_t first =
        texture.gpu_addr +
        (texture.in_mip_tail ? texture.mip_tail_offset : texture.layer_mip_offset_bytes);
    uint32_t current = 0;
    for (uint32_t layer = 0; layer < layers; ++layer)
        current +=
            layer_is_in_guest_memory(cache, first + uint64_t{layer} * texture.layer_stride_bytes);
    return current;
}

// The layers now in memory are plain texels, so metadata that still says "cleared" from before they
// were drawn would hide them. It says so for all of them at once.
inline void forget_clear_before_layers(const RttCache& cache,
                                       const prosper::gpu::ShaderResource& texture) {
    StorageDccPlane plane;
    if (texture.dcc_metadata_host_data || resolve_storage_dcc_plane(texture, plane) ||
        !plane.data ||
        !(storage_dcc_plane_is_zero_clear(plane) || storage_dcc_plane_is_colour_clear(plane)))
        return;
    const uint32_t layers = texture.img_dim == 3u ? 6u : std::max(texture.depth, 1u);
    const uint32_t drawn = layers_in_guest_memory(cache, texture, layers);
    if (drawn != layers) {
        static std::set<uint64_t> reported;
        if (reported.size() < 64u && reported.insert(texture.gpu_addr).second)
            std::fprintf(stderr,
                         "[render-layer] texture 0x%llx reads as cleared: its metadata says so and "
                         "only %u of its %u layers were drawn since\n",
                         static_cast<unsigned long long>(texture.gpu_addr), drawn, layers);
        return;
    }
    // Announced first: a watch keeps the pages read-only until then.
    prosper::host::guest_write_watch_notify_host_write(texture.metadata_addr, plane.bytes);
    if (!prosper::gpu::guest_writable(texture.metadata_addr, static_cast<uint32_t>(plane.bytes)))
        return;
    std::memset(plane.data, 0xff, plane.bytes);
    prosper::host::guest_write_watch_notify_host_write_done(texture.metadata_addr, plane.bytes);
    prosper::gpu::note_guest_bytes_replaced(texture.metadata_addr, plane.bytes);
}

// Every such target that `texture` reads and guest memory does not have yet. True when memory changed:
// whoever decoded these bytes before has to do it again.
inline bool write_back_layers(RttCache& cache, const prosper::gpu::ShaderResource& texture,
                              SubmissionBatch* batch = nullptr) {
    if (g_layer_targets.empty() || texture.host_data) return false;
    const uint64_t bytes =
        std::max<uint64_t>(1u, prosper::gpu::gpu_capture_resource_footprint(texture));
    struct Layer {
        uint64_t base;
        RttSurf* surface;
        LayerBytes range;
    };
    std::vector<Layer> layers;
    // All of them are judged before the first write, which the watches of its neighbours may see.
    for (auto it = g_layer_targets.begin(); it != g_layer_targets.end();) {
        const auto entry = cache.find(it->first);
        if (entry == cache.end() || !entry->second.guest_layout.block) {
            it = g_layer_targets.erase(it);
            continue;
        }
        const auto& [base, target] = *it++;
        RttSurf& surface = entry->second;
        if (surface.written_back || surface.volume_depth || surface.dcc_metadata_dirty ||
            !(surface.gpu_valid || surface.rgba || surface.has_uniform_color))
            continue;
        const LayerBytes range = layer_guest_bytes(surface.guest_layout);
        if (!range.bytes ||
            !live_rtt_ranges_overlap(range.begin, range.bytes, texture.gpu_addr, bytes))
            continue;
        const char* why_not = nullptr;
        if (target.since_drawn &&
            target.since_drawn.query() == prosper::host::GuestWriteWatchQuery::Dirty)
            why_not = "the game wrote there after the draw";
        else if (drawn_over(cache, surface, range, target.drawn))
            why_not = "a later target lies over it";
        surface.written_back = why_not != nullptr;   // memory has the newer content
        if (!why_not && guest_write_is_queued(range)) why_not = "a write there is still queued";
        if (!why_not && any_volume_target(cache, [&](uint64_t volume, const RttSurf& owner) {
                return unpublished_volume_blocks_read(volume, owner, range.begin, range.bytes);
            }))
            why_not = "a 3D target holds these bytes";
        if (why_not)
            report_layer(base, surface, why_not);
        else
            layers.push_back({base, &surface, range});
    }
    bool written = false;
    for (const Layer& layer : layers) {
        const char* why_not = write_back_layer(layer.base, *layer.surface, layer.range, batch);
        written |= !why_not;
        // This write is no change by the game.
        LayerTarget& target = g_layer_targets[layer.base];
        if (!why_not && target.since_drawn && !target.since_drawn.rearm()) target.since_drawn = {};
        report_layer(layer.base, *layer.surface, why_not);
    }
    if (!written) return false;
    guest_gpu_write_drain_epoch().fetch_add(1, std::memory_order_relaxed);
    if (texture.compression_enabled) forget_clear_before_layers(cache, texture);
    return true;
}

}   // namespace prosper::frontend
