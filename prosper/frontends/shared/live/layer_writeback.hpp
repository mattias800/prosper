#pragma once
// Writes array slices, cube faces and mip levels that the renderer drew back to guest memory.
// The renderer keeps each as a 2D image of its own, at the address where its bytes start. A draw that
// reads exactly one is served that image, see tail_level_target() for a level inside the packed mip
// tail. A reader of all six faces of a cube takes guest memory, which does not have them: The
// Forgotten City's sky light read the colour its cube had been cleared to before the sky was drawn
// (#1890).
#include "gpu/execute/renderer_volume_publication.hpp"
#include "gpu/resources/cube_sampling.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "shared/live/folded_target_bits.hpp"
#include "shared/live/live_renderer_internal.hpp"
#include "shared/live/retired_watches.hpp"
#include "shared/live/storage_dcc_plane.hpp"
#include "shared/live/volume_publisher.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace prosper::frontend {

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

// What the renderer knows about a target since it was last drawn.
struct DrawnTarget {
    DrawnTarget() = default;
    ~DrawnTarget() { retired_watches().keep(watched, std::move(since_drawn)); }
    DrawnTarget(const DrawnTarget&) = delete;
    DrawnTarget& operator=(const DrawnTarget&) = delete;

    uint64_t number = 0;   // the later draw has the larger one
    uint64_t present = 0;   // the presented frame of the last draw
    // Whether the game wrote to the memory after the draw. Only for a target with pages of its own, or
    // that shares them with nothing but the other levels of its tail.
    prosper::host::GuestWriteWatch since_drawn;
    LayerBytes watched;
    bool was_a_face = false;   // see take_faces_drawn_as_plain_targets()
    bool overwritten_by_game() const {
        return since_drawn && since_drawn.query() == prosper::host::GuestWriteWatchQuery::Dirty;
    }
};
// Targets that were ever one layer or level of several. An entry may have been replaced since.
inline std::set<uint64_t> g_layer_targets;

// Pools that games stream into reuse the memory of small targets. A larger one has no watch: with
// watches up to 64 MiB, three games were 3 to 11 % slower.
inline constexpr uint64_t kWatchedPlainTargetBytes = 1u << 20;

// A pass, or a resolve, just replaced the content of the target at `base`.
inline void note_target_guest_layout(uint64_t base, RttSurf& surface,
                                     const prosper::gpu::TargetGuestLayout& layout) {
    surface.guest_layout = layout;
    if (layout.one_of_several)
        g_layer_targets.insert(base);
    else
        g_layer_targets.erase(base);
    if (!layout.block) {
        surface.drawn.reset();
        return;
    }
    static uint64_t draws = 0;
    // A resolve copies the record of its source.
    if (!surface.drawn || surface.drawn.use_count() > 1)
        surface.drawn = std::make_shared<DrawnTarget>();
    DrawnTarget& target = *surface.drawn;
    target.number = ++draws;
    target.present = prosper::gpu::present_count();
    const LayerBytes range = layer_guest_bytes(layout);
    if (std::exchange(target.watched, range) != range) target.since_drawn = {};
    constexpr uint64_t kPageMask = 0xfffu;
    if (!range.bytes || ((range.begin | range.bytes) & kPageMask) ||
        (!layout.one_of_several && !target.was_a_face && range.bytes > kWatchedPlainTargetBytes))
        target.since_drawn = {};
    else if (!target.since_drawn || !target.since_drawn.rearm()) {
        target.since_drawn = retired_watches().take(range);
        if (!target.since_drawn || !target.since_drawn.rearm())
            target.since_drawn = prosper::host::GuestWriteWatch::create(range.begin, range.bytes);
        // Pages that another watch already saw change join as changed; the draw is newer than that.
        if (target.since_drawn) (void)target.since_drawn.rearm();
    }
    // A watch that cannot be armed would call everything changed.
    if (target.since_drawn &&
        target.since_drawn.query() != prosper::host::GuestWriteWatchQuery::Unchanged)
        target.since_drawn = {};
}

inline VkFormat host_format(const RttSurf& surface) {
    return prosper::test::backend_color_format(surface.format);
}

// The renderer's texels are the guest's, or are once red and blue have changed places.
inline bool guest_format_is_swapped_integer(const RttSurf& surface, VkFormat format) {
    return guest_format_is_bgra_integer(surface.guest_format) && color_texel_bytes(format) == 4u &&
           format != VK_FORMAT_A2B10G10R10_UNORM_PACK32;
}

// The texels of a target as the guest keeps them, row by row. Null when `texels` has them, else why
// not.
inline const char* guest_texels(uint64_t base, RttSurf& surface, std::vector<uint8_t>& texels,
                                SubmissionBatch* batch, bool keep_readback = false) {
    const prosper::gpu::TargetGuestLayout& layout = surface.guest_layout;
    const VkFormat format = host_format(surface);
    if (!surface.gpu_valid && !surface.rgba && !surface.has_uniform_color)
        return "its pixels are gone, or a clear of it is still to be applied";
    if (surface.w != layout.width || surface.h != layout.height)
        return "the renderer keeps it at another size";
    const bool bgra_integer = guest_format_is_swapped_integer(surface, format);
    if (!(bgra_integer || live_target_holds_guest_bits(surface.guest_format, format)) ||
        color_texel_bytes(format) != layout.bytes_per_texel)
        return "the renderer keeps it in another form";
    const uint64_t bytes = uint64_t{surface.w} * surface.h * layout.bytes_per_texel;
    if (surface.has_uniform_color) materialize_uniform_rtt(surface);
    if (surface.rgba && surface.rgba->size() == bytes) {
        texels = *surface.rgba;
    } else {
        std::string error;
        if (!complete_batch(batch) ||
            !prosper::test::readback_persistent_color_target(base, surface.w, surface.h, format,
                                                             texels, error) ||
            texels.size() != bytes)
            return "its image could not be read";
        if (keep_readback) surface.rgba = std::make_shared<const std::vector<uint8_t>>(texels);
    }
    if (bgra_integer || live_target_component_order_bgra(surface.guest_format, format)) {
        if (format == VK_FORMAT_A2B10G10R10_UNORM_PACK32)
            swap_rgb10a2_red_blue(texels);
        else
            swap_rgba8_red_blue(texels);
    }
    return nullptr;
}

// Puts them into `block`, a copy of the guest bytes that layer_guest_bytes() names or those
// themselves. Sibling levels share a tail block and keep their bytes.
inline void lay_out_as_guest(uint8_t* block, uint64_t block_bytes,
                             const std::vector<uint8_t>& texels,
                             const prosper::gpu::TargetGuestLayout& layout) {
    const uint32_t bpt = layout.bytes_per_texel;
    if (layout.in_tail) {
        prosper::gpu::tile_surface_level(block, block_bytes, texels.data(), layout.width,
                                         layout.height, layout.tile_mode, bpt, layout.tail_x,
                                         layout.tail_y);
    } else if (layout.tile_mode) {
        prosper::gpu::tile_surface(block, texels.data(), layout.width, layout.height,
                                   layout.tile_mode, 0, bpt);
    } else {
        const size_t row = size_t{layout.width} * bpt;
        const size_t pitch = block_bytes / layout.height;
        for (size_t y = 0; y < layout.height; ++y)
            std::memcpy(block + y * pitch, texels.data() + y * row, row);
    }
}

// Levels of one packed tail share its block without sharing bytes.
inline bool levels_of_one_tail(const RttSurf& a, const RttSurf& b) {
    return a.guest_layout.in_tail && b.guest_layout.in_tail &&
           a.guest_layout.block == b.guest_layout.block &&
           a.guest_layout.tile_mode == b.guest_layout.tile_mode &&
           a.guest_layout.bytes_per_texel == b.guest_layout.bytes_per_texel;
}

// The watches of the levels that share a tail block with `surface`, itself included, and that saw no
// write by the game: writing one level back is no change to the others. The watch is of the whole
// block, so a write by the game into one level counts for all of them.
inline std::vector<DrawnTarget*> clean_watches_of_tail(const RttCache& cache,
                                                       const RttSurf& surface) {
    std::vector<DrawnTarget*> clean;
    if (!surface.guest_layout.in_tail) return clean;
    for (const auto& [base, level] : cache)
        if (level.drawn && levels_of_one_tail(level, surface) && level.drawn->since_drawn &&
            !level.drawn->overwritten_by_game())
            clean.push_back(level.drawn.get());
    return clean;
}

// After the guest bytes of `surface` were replaced by its texels, which is no change by the game.
// `clean`: see clean_watches_of_tail, from before that.
inline void note_layer_written(RttSurf& surface, const LayerBytes& range,
                               const std::vector<DrawnTarget*>& clean) {
    prosper::host::guest_write_watch_notify_host_write_done(range.begin, range.bytes);
    prosper::gpu::note_guest_bytes_replaced(range.begin, range.bytes);
    surface.written_back = true;
    if (surface.drawn && surface.drawn->since_drawn && !surface.drawn->since_drawn.rearm())
        surface.drawn->since_drawn = {};
    for (DrawnTarget* level : clean)
        if (!level->since_drawn.rearm()) level->since_drawn = {};
}

// Null when it was written, else why not.
inline const char* write_back_layer(const RttCache& cache, uint64_t base, RttSurf& surface,
                                    const LayerBytes& range, SubmissionBatch* batch) {
    const bool linear = !surface.guest_layout.tile_mode;
    if (linear && surface.guest_layout.one_of_several) return "a linear array";
    std::vector<uint8_t> texels;
    if (const char* why_not = guest_texels(base, surface, texels, batch)) return why_not;
    // Draws recorded before this may read the bytes in place.
    if (!complete_batch(batch)) return "the draws before it did not complete";
    // No readback has waited for the GPU when the CPU had the texels.
    prosper::gpu::retire_work_that_uses(range.begin, range.bytes,
                                        prosper::gpu::RetireReason::LayerWriteback);
    // After every wait for the GPU, in which the game may write.
    const std::vector<DrawnTarget*> clean = clean_watches_of_tail(cache, surface);
    // A watch keeps its pages read-only until a write is announced.
    prosper::host::guest_write_watch_notify_host_write(range.begin, range.bytes);
    if (range.bytes > UINT32_MAX ||
        !prosper::gpu::guest_writable(range.begin, static_cast<uint32_t>(range.bytes)))
        return "its guest memory cannot be written";
    if (!surface.guest_layout.in_tail && !linear)   // every byte of the range
        prosper::host::guest_write_watch_notify_host_overwrite(range.begin, range.bytes);
    lay_out_as_guest(reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(range.begin)), range.bytes,
                     texels, surface.guest_layout);
    note_layer_written(surface, range, clean);
    return nullptr;
}

// Whether a target drawn later lies over these bytes: games reuse the memory of transient targets.
inline bool drawn_over(const RttCache& cache, const RttSurf& surface, const LayerBytes& range,
                       uint64_t drawn) {
    return std::ranges::any_of(cache, [&](const auto& entry) {
        const RttSurf& later = entry.second;
        if (!later.drawn || later.drawn->number <= drawn) return false;
        const LayerBytes other = layer_guest_bytes(later.guest_layout);
        return other.bytes &&
               live_rtt_ranges_overlap(other.begin, other.bytes, range.begin, range.bytes) &&
               !levels_of_one_tail(later, surface);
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

// Whether the renderer has content of this target that memory does not.
inline bool may_be_written_back(const RttSurf& surface) {
    return surface.drawn && !surface.written_back && !surface.volume_depth &&
           !surface.dcc_metadata_dirty &&
           (surface.gpu_valid || surface.rgba || surface.has_uniform_color);
}

// Null when the target may be written over its guest bytes, else why not.
inline const char* why_memory_keeps_its_bytes(RttCache& cache, RttSurf& surface,
                                              const LayerBytes& range) {
    const char* newer = nullptr;
    if (surface.drawn->overwritten_by_game())
        newer = "the game wrote there after the draw";
    else if (drawn_over(cache, surface, range, surface.drawn->number))
        newer = "a later target lies over it";
    surface.written_back = newer != nullptr;   // memory has the newer content
    if (newer) return newer;
    if (guest_write_is_queued(range)) return "a write there is still queued";
    if (any_volume_target(cache, [&](uint64_t volume, const RttSurf& owner) {
            return unpublished_volume_blocks_read(volume, owner, range.begin, range.bytes);
        }))
        return "a 3D target holds these bytes";
    return nullptr;
}

// Draws that sampled one level of a packed tail in the renderer's own image of it. For tests.
inline std::atomic<uint64_t>& tail_levels_sampled_in_place() {
    static std::atomic<uint64_t> count{0};
    return count;
}

// The target that is exactly the one tail level `texture` reads, when nothing newer is in guest
// memory and `usable(address, target)` says that the draw can bind it; else the cache's end. Guest
// memory is then left stale, so the caller must take the image. Without a watch nobody would know that
// the game has since put something else there. A game that builds a mip chain draws
// each level from the one before, and the way through guest memory costs, for every level, a wait for
// the GPU, two copies and tiling there and back on the CPU.
template <typename Usable>
inline RttCache::iterator
tail_level_target(RttCache& cache, const prosper::gpu::ShaderResource& texture, Usable&& usable) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): launch-environment read; no concurrent edits.
    if (PROSPER_ENV_ON("PROSPER_NO_TAIL_LEVEL_SAMPLING")) return cache.end();
    if (!texture.in_mip_tail || texture.host_data ||
        texture.cls != prosper::gpu::ResourceClass::Texture || texture.img_dim != 1u ||
        texture.depth > 1u || texture.sample_count > 1u || texture.declared_mip_levels > 1u)
        return cache.end();
    const auto entry = cache.find(texture.gpu_addr + texture.mip_tail_offset);
    if (entry == cache.end()) return entry;
    RttSurf& surface = entry->second;
    const prosper::gpu::TargetGuestLayout& layout = surface.guest_layout;
    if (!layout.in_tail || layout.block != texture.gpu_addr || layout.width != texture.width ||
        layout.height != texture.height || layout.tile_mode != texture.tile_mode ||
        layout.tail_x != texture.mip_tail_x || layout.tail_y != texture.mip_tail_y ||
        !live_target_is_viewed_as_drawn(surface.guest_format, host_format(surface), texture.format,
                                        texture.num_components) ||
        surface.w != layout.width || surface.h != layout.height || !surface.gpu_valid ||
        !may_be_written_back(surface) || !surface.drawn->since_drawn ||
        !usable(entry->first, surface) ||
        why_memory_keeps_its_bytes(cache, surface, layer_guest_bytes(layout)))
        return cache.end();
    tail_levels_sampled_in_place().fetch_add(1, std::memory_order_relaxed);
    return entry;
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
    return entry != cache.end() && entry->second.guest_layout.one_of_several &&
           entry->second.written_back;
}

// How many of `layers` layers of `texture`, from `begin` on, memory has as the renderer drew them.
inline uint32_t layers_in_guest_memory(const RttCache& cache,
                                       const prosper::gpu::ShaderResource& texture, uint32_t begin,
                                       uint32_t layers) {
    const uint64_t first =
        texture.gpu_addr +
        (texture.in_mip_tail ? texture.mip_tail_offset : texture.layer_mip_offset_bytes);
    uint32_t current = 0;
    for (uint32_t layer = begin; layer < begin + layers; ++layer)
        current +=
            layer_is_in_guest_memory(cache, first + uint64_t{layer} * texture.layer_stride_bytes);
    return current;
}

// Marks `layers` layers of `texture`, whose metadata is `plane`, as plain texels when all were drawn.
inline void forget_clear_of_drawn_layers(const RttCache& cache,
                                         const prosper::gpu::ShaderResource& texture,
                                         const StorageDccPlane& plane, uint32_t begin,
                                         uint32_t layers) {
    if (!(storage_dcc_plane_is_zero_clear(plane) || storage_dcc_plane_is_colour_clear(plane)))
        return;
    const uint32_t drawn = layers_in_guest_memory(cache, texture, begin, layers);
    if (drawn != layers) {
        static std::set<uint64_t> reported;
        if (reported.size() < 64u && reported.insert(texture.gpu_addr).second)
            std::fprintf(stderr,
                         "[render-layer] texture 0x%llx reads as cleared: its metadata says so and "
                         "only %u of its %u layers were drawn since\n",
                         static_cast<unsigned long long>(texture.gpu_addr), drawn, layers);
        return;
    }
    const auto address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(plane.data));
    prosper::gpu::retire_work_that_uses(address, plane.bytes,
                                        prosper::gpu::RetireReason::LayerWriteback);
    // Announced first: a watch keeps the pages read-only until then.
    prosper::host::guest_write_watch_notify_host_write(address, plane.bytes);
    if (!prosper::gpu::guest_writable(address, static_cast<uint32_t>(plane.bytes))) return;
    std::memset(plane.data, 0xff, plane.bytes);
    prosper::host::guest_write_watch_notify_host_write_done(address, plane.bytes);
    prosper::gpu::note_guest_bytes_replaced(address, plane.bytes);
}

// The layers now in memory are plain texels, so metadata that still says "cleared" from before they
// were drawn would hide them. It says so for all of them at once, or for each cube of an array.
inline void forget_clear_before_layers(const RttCache& cache,
                                       const prosper::gpu::ShaderResource& texture) {
    StorageDccPlane plane;
    if (texture.dcc_metadata_host_data || resolve_storage_dcc_plane(texture, plane) || !plane.data)
        return;
    const bool cube = texture.img_dim == 3u;
    const uint32_t layers = cube ? 6u : std::max(texture.depth, 1u);
    forget_clear_of_drawn_layers(cache, texture, plane, 0, layers);
    if (!cube || !prosper::gpu::cube_metadata_is_by_face(texture)) return;
    for (uint32_t face = layers; face < prosper::gpu::cube_faces(texture); face += layers) {
        plane.data += plane.bytes;
        if (!prosper::gpu::guest_readable(reinterpret_cast<uintptr_t>(plane.data),
                                          static_cast<uint32_t>(plane.bytes)))
            return;
        forget_clear_of_drawn_layers(cache, texture, plane, face, layers);
    }
}

// A game can draw a cube's faces as six 2D targets that say nothing of a cube. GTA V does so with its
// reflections, and the cube then showed whatever its memory had held before. A target without a watch
// may be a dead one whose memory has the texels of a newer cube, so it counts only when it was drawn
// just now; its next draw gets a watch.
inline void take_faces_drawn_as_plain_targets(RttCache& cache,
                                              const prosper::gpu::ShaderResource& cube) {
    if (cube.img_dim != 3u || cube.in_mip_tail || !cube.tile_mode || !cube.layer_stride_bytes)
        return;
    for (uint32_t face = 0; face < prosper::gpu::cube_faces(cube); ++face) {
        const uint64_t base =
            cube.gpu_addr + cube.layer_mip_offset_bytes + uint64_t{face} * cube.layer_stride_bytes;
        const auto entry = cache.find(base);
        if (entry == cache.end() || !entry->second.drawn) continue;
        RttSurf& surface = entry->second;
        prosper::gpu::TargetGuestLayout& layout = surface.guest_layout;
        if (layout.one_of_several || layout.block != base || layout.in_tail ||
            layout.width != cube.width || layout.height != cube.height ||
            layout.tile_mode != cube.tile_mode ||
            layout.bytes_per_texel != guest_view_texel_bytes(cube.format, cube.num_components))
            continue;
        DrawnTarget& target = *surface.drawn;
        target.was_a_face = true;
        if (!target.since_drawn && prosper::gpu::present_count() - target.present > 1u) continue;
        layout.one_of_several = true;
        g_layer_targets.insert(base);
    }
}

// Every such target that `texture` reads and guest memory does not have yet. True when memory changed:
// whoever decoded these bytes before has to do it again.
inline bool write_back_layers(RttCache& cache, const prosper::gpu::ShaderResource& texture,
                              SubmissionBatch* batch = nullptr) {
    if (texture.host_data) return false;
    take_faces_drawn_as_plain_targets(cache, texture);
    if (g_layer_targets.empty()) return false;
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
        const auto entry = cache.find(*it);
        if (entry == cache.end() || !entry->second.guest_layout.one_of_several ||
            !entry->second.drawn) {
            it = g_layer_targets.erase(it);
            continue;
        }
        const uint64_t base = *it++;
        RttSurf& surface = entry->second;
        if (!may_be_written_back(surface)) continue;
        const LayerBytes range = layer_guest_bytes(surface.guest_layout);
        if (!range.bytes ||
            !live_rtt_ranges_overlap(range.begin, range.bytes, texture.gpu_addr, bytes))
            continue;
        if (const char* why_not = why_memory_keeps_its_bytes(cache, surface, range))
            report_layer(base, surface, why_not);
        else
            layers.push_back({base, &surface, range});
    }
    bool written = false;
    for (const Layer& layer : layers) {
        const char* why_not =
            write_back_layer(cache, layer.base, *layer.surface, layer.range, batch);
        written |= !why_not;
        report_layer(layer.base, *layer.surface, why_not);
    }
    if (!written) return false;
    guest_gpu_write_drain_epoch().fetch_add(1, std::memory_order_relaxed);
    if (texture.compression_enabled) forget_clear_before_layers(cache, texture);
    return true;
}

}   // namespace prosper::frontend
