#include "shared/live/submit_renderer/volume_target_contents.hpp"

#include "gpu/capture/color_target_formats.hpp"
#include "gpu/diagnostics/recent_guest_writes.hpp"
#include "gpu/texture/tile.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "shared/compute/host_image_census.hpp"
#include "shared/live/live_target_format.hpp"
#include "shared/live/submit_renderer/image_resources.hpp"
#include "shared/live/volume_publisher.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <utility>

namespace prosper::frontend::submit_renderer {

namespace {

// The slices of this volume the renderer holds: all of the view, some of the volume, or none.
enum class Held : uint8_t { None, Some, View };

Held renderer_holds(const VolumeSlotLoad& load, VkFormat format) {
    const VolumeProducerShape& shape = load.shape;
    const auto* target = prosper::test::find_persistent_color_target(
        load.base, shape.layout.width, shape.layout.height, format, false, shape.depth);
    if (!target || target->volume_guest_bytes != shape.physical_bytes) return Held::None;
    prosper::test::BackendVolumeSlot view;
    view.depth = shape.depth;
    view.first_slice = load.first_slice;
    view.slice_count = load.slice_count;
    if (prosper::test::volume_view_slices_valid(*target, view)) return Held::View;
    return std::ranges::any_of(target->valid_volume_slices, [](auto valid) { return valid != 0; })
               ? Held::Some
               : Held::None;
}

// The volume as a sampled image of the format the target's texels have.
bool describe_volume(const VolumeSlotLoad& load, VkFormat format,
                     prosper::gpu::ShaderResource& source) {
    const prosper::gpu::VolumeGuestLayout& layout = load.shape.layout;
    prosper::gpu::LiveTargetPixelFormat readable{};
    if (!live_target_readable_format(load.guest_format, format, readable) ||
        live_target_component_order_bgra(load.guest_format, format) ||
        prosper::test::backend_color_bytes_per_pixel(format) != layout.bytes_per_texel)
        return false;
    source.cls = prosper::gpu::ResourceClass::Texture;
    if (const auto* row = prosper::gpu::color_target_format(readable)) {
        source.format = row->view;
        source.num_components = row->components;
    }
    // As every T# is sized (its texels without the tiling's padding): part of an image's identity.
    source.size = layout.width * layout.height * layout.depth * layout.bytes_per_texel;
    source.gpu_addr = load.base;
    source.img_dim = 2;
    source.tile_mode = layout.tile_mode;
    source.width = layout.width;
    source.height = layout.height;
    source.depth = layout.depth;
    return true;
}

// The image a dispatch stored this volume to, if nothing has written the memory since.
bool borrow_volume(const VolumeSlotLoad& load, VkFormat format,
                   const prosper::gpu::ShaderResource& source, LiveComputeImageImport& image) {
    const uint64_t bytes = live_compute_graphics_import_guest_bytes(
        source, prosper::gpu::gpu_capture_resource_footprint(source));
    if (!bytes || !import_live_compute_storage_image(source, bytes, image)) return false;
    const auto& context = prosper::test::render_vk_ctx();
    const bool usable =
        image.valid() && context.ok && image.device == static_cast<void*>(context.dev) &&
        image.native_format == static_cast<uint32_t>(format) &&
        image.width == load.shape.layout.width && image.height == load.shape.layout.height &&
        image.depth == load.shape.layout.depth;
    live_compute_record_image_borrow_renderer_verdict(usable);
    if (!usable) image = {};
    return usable;
}

const char* read_volume(const VolumeSlotLoad& load, const prosper::gpu::ShaderResource& source,
                        std::vector<uint8_t>& texels) {
    const prosper::gpu::VolumeGuestLayout& layout = load.shape.layout;
    const size_t bytes = load.shape.physical_bytes;
    DecodeScratchPool::Lease lease;
    size_t got = 0;
    const bool no_direct = false;
    const uint8_t* const guest =
        stage_tiled_shader_resource(source, no_direct, lease, load.base, bytes, got);
    if (got != bytes) return "unreadable memory";
    texels.resize(size_t{layout.width} * layout.height * layout.depth * layout.bytes_per_texel);
    if (prosper::gpu::detile_volume(texels.data(), guest, got, layout.width, layout.height,
                                    layout.depth, layout.tile_mode, layout.bytes_per_texel))
        return nullptr;
    texels.clear();
    return "tiling";
}

// A volume that came from memory on the CPU, and who wrote it there: that write could have stayed
// on the GPU.
void note_volume_read(const prosper::gpu::ShaderResource& source, size_t bytes) {
    host_image_census().note("draw-target", source, bytes, "no-compute-result-to-copy");
    static std::atomic<uint32_t> reads{0};
    if (const uint32_t n = reads.fetch_add(1, std::memory_order_relaxed); n < 16 || n % 4096 < 8)
        std::fprintf(
            stderr, "[render-volume] target 0x%llx %ux%ux%u was read from memory: %s\n",
            static_cast<unsigned long long>(source.gpu_addr), source.width, source.height,
            source.depth,
            prosper::gpu::describe_recent_guest_write(source.gpu_addr, source.size).c_str());
}

// Whether a renderer version of these bytes exists that memory has not seen.
bool claimed_by_renderer(RttCache& cache, uint64_t base, uint64_t bytes) {
    return any_volume_target(cache, [&](uint64_t owner, const RttSurf& surface) {
        return unpublished_volume_blocks_read(owner, surface, base, bytes);
    });
}

// The colour the volume was cleared to, when its compression metadata says that of every block. The
// game then never wrote the texels: Kena's light volume, on its first use, was a freed allocation full
// of NaNs with metadata of 0x40, "black, alpha one".
//
// prosper never writes metadata, so a clear can be older than the bytes. For a target it tracks, the
// surface's own flags say which came last; for any other, the order of prosper's own writes does, and
// only a clear it still remembers and that nothing followed counts. Writes are forgotten oldest first,
// so with the clear remembered a later write to the texels is too.
std::optional<std::array<float, 4>> metadata_clear(RttCache& cache, const VolumeSlotLoad& load,
                                                   VkFormat format) {
    const auto entry = cache.find(load.base);
    const bool tracked = entry != cache.end() && entry->second.dcc_metadata_addr &&
                         (!load.metadata || entry->second.dcc_metadata_addr == load.metadata);
    const uint64_t metadata = tracked ? entry->second.dcc_metadata_addr : load.metadata;
    const prosper::gpu::VolumeGuestLayout& layout = load.shape.layout;
    const size_t bytes = prosper::gpu::gfx10_dcc_metadata_bytes(
        layout.width, layout.height, layout.depth, layout.tile_mode, layout.bytes_per_texel, true);
    if (!metadata || !bytes) return std::nullopt;
    bool remembered = true;
    if (tracked) {
        if (!entry->second.dcc_metadata_dirty || !entry->second.dcc_metadata_written)
            return std::nullopt;
    } else {
        if (claimed_by_renderer(cache, load.base, load.shape.physical_bytes)) return std::nullopt;
        const uint64_t cleared = prosper::gpu::recent_guest_write_serial(metadata, bytes);
        remembered = cleared != 0;
        if (remembered && prosper::gpu::recent_guest_write_serial(
                              load.base, load.shape.physical_bytes) >= cleared)
            return std::nullopt;
    }
    prosper::host::bring_guest_bytes_home(metadata, bytes,
                                          prosper::host::GuestResultReader::Graphics);
    std::vector<uint8_t> codes(bytes);
    if (safe_copy(codes.data(), metadata, bytes) != bytes ||
        codes[0] == 0xff)   // every block uncompressed: the bytes are the texels
        return std::nullopt;
    prosper::gpu::LiveTargetPixelFormat readable{};
    const auto* row = live_target_readable_format(load.guest_format, format, readable)
                          ? prosper::gpu::color_target_format(readable)
                          : nullptr;
    std::array<uint8_t, 4> rgba{};
    const bool decoded = row && !live_target_component_order_bgra(load.guest_format, format) &&
                         uniform_clear_texel(format, {}).size == layout.bytes_per_texel &&
                         prosper::gpu::gfx10_dcc_fast_clear_rgba8(rgba.data(), 1, codes.data(),
                                                                  bytes, row->components, true);
    // Called on the render thread only. A game clears the same few volumes every frame.
    static std::set<std::pair<uint64_t, bool>> reported;
    if (reported.size() < 64 && reported.emplace(load.base, decoded).second)
        std::fprintf(stderr,
                     "[render-volume] target 0x%llx %ux%ux%u: compression metadata 0x%llx starts "
                     "with 0x%02x: %s\n",
                     static_cast<unsigned long long>(load.base), layout.width, layout.height,
                     layout.depth, static_cast<unsigned long long>(metadata), codes[0],
                     !decoded     ? "no single clear colour prosper can decode"
                     : remembered ? "cleared, starts from that colour"
                                  : "a clear, but whether the texels are newer is not known");
    if (!decoded || !remembered) return std::nullopt;
    std::array<float, 4> color{};
    std::ranges::transform(rgba, color.begin(), [](uint8_t v) { return v ? 1.0f : 0.0f; });
    return color;
}

}   // namespace

const char* bring_volume_memory_current(RttCache& cache, bool invalidate_ds, uint64_t base,
                                        uint64_t bytes, SubmissionBatch* batch) {
    const auto entry = cache.find(base);
    // 0xff marks every block uncompressed: the colour plane speaks for itself.
    if (entry != cache.end() && entry->second.dcc_metadata_dirty &&
        entry->second.dcc_metadata_written && entry->second.dcc_uniform_write_byte != 0xff)
        return "its compression metadata was cleared";
    if (!claimed_by_renderer(cache, base, bytes)) return nullptr;
    publish_volumes_for_draw(cache, invalidate_ds, base, bytes, {}, batch);
    return claimed_by_renderer(cache, base, bytes)
               ? "a renderer version of it cannot be written back"
               : nullptr;
}

VolumeStart volume_target_contents(RttCache& cache, bool invalidate_ds, const VolumeSlotLoad& load,
                                   SubmissionBatch* batch) {
    VolumeStart start;
    const VkFormat format = prosper::test::backend_color_format(load.guest_format);
    if (!load.base || !load.shape.proven()) return start;
    const Held held = renderer_holds(load, format);
    if (held == Held::View) return start;
    if (held == Held::None) {
        if (const auto color = metadata_clear(cache, load, format)) {
            const ClearTexel texel = uniform_clear_texel(format, *color);
            if (!load.first_slice && load.slice_count >= load.shape.layout.depth) {
                start.clear = color;
            } else {
                // The pass clears only the slices it draws to: give the volume all of them.
                start.texels.resize(size_t{load.shape.layout.width} * load.shape.layout.height *
                                    load.shape.layout.depth * texel.size);
                for (size_t at = 0; at < start.texels.size(); at += texel.size)
                    std::memcpy(start.texels.data() + at, texel.bytes.data(), texel.size);
            }
            return start;
        }
    }
    // Slices beside the view that it does hold mean an earlier pass started without memory, because
    // memory was not current: nothing has made it so since. With none left, a write may have ended a
    // version of which memory saw nothing.
    const char* why = held == Held::Some
                          ? "the renderer holds other slices of it"
                          : bring_volume_memory_current(cache, invalidate_ds, load.base,
                                                        load.shape.physical_bytes, batch);
    if (!why) {
        prosper::gpu::ShaderResource source;
        if (!describe_volume(load, format, source))
            why = "format";
        else if (borrow_volume(load, format, source, start.image))
            gpu_detile_counters().volumes_lent.fetch_add(1, std::memory_order_relaxed);
        else if (why = read_volume(load, source, start.texels); !why)
            note_volume_read(source, start.texels.size());
    }
    if (why) {
        static std::atomic<uint32_t> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 32)
            std::fprintf(stderr,
                         "[render-volume] target 0x%llx %ux%ux%u starts from its clear colour, not "
                         "from what memory holds: %s\n",
                         static_cast<unsigned long long>(load.base), load.shape.layout.width,
                         load.shape.layout.height, load.shape.layout.depth, why);
    }
    return start;
}

}   // namespace prosper::frontend::submit_renderer
