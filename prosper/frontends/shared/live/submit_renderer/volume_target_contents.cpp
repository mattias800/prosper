#include "shared/live/submit_renderer/volume_target_contents.hpp"

#include "gpu/texture/tile.hpp"
#include "shared/live/live_target_format.hpp"
#include "shared/live/submit_renderer/image_resources.hpp"
#include "shared/live/volume_publisher.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>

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

const char* read_volume(const VolumeSlotLoad& load, VkFormat format, std::vector<uint8_t>& texels) {
    const prosper::gpu::VolumeGuestLayout& layout = load.shape.layout;
    prosper::gpu::LiveTargetPixelFormat readable{};
    if (!live_target_readable_format(load.guest_format, format, readable) ||
        live_target_component_order_bgra(load.guest_format, format) ||
        prosper::test::backend_color_bytes_per_pixel(format) != layout.bytes_per_texel)
        return "format";
    prosper::gpu::ShaderResource source;
    source.gpu_addr = load.base;
    source.img_dim = 2;
    source.tile_mode = layout.tile_mode;
    source.width = layout.width;
    source.height = layout.height;
    source.depth = layout.depth;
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

}   // namespace

const char* bring_volume_memory_current(RttCache& cache, bool invalidate_ds, uint64_t base,
                                        uint64_t bytes, SubmissionBatch* batch) {
    const auto entry = cache.find(base);
    // 0xff marks every block uncompressed: the colour plane speaks for itself.
    if (entry != cache.end() && entry->second.dcc_metadata_dirty &&
        entry->second.dcc_metadata_written && entry->second.dcc_uniform_write_byte != 0xff)
        return "its compression metadata was cleared";
    const auto claimed = [&] {
        return any_volume_target(cache, [&](uint64_t owner, const RttSurf& surface) {
            return unpublished_volume_blocks_read(owner, surface, base, bytes);
        });
    };
    if (!claimed()) return nullptr;
    publish_volumes_for_draw(cache, invalidate_ds, base, bytes, {}, batch);
    return claimed() ? "a renderer version of it cannot be written back" : nullptr;
}

std::vector<uint8_t> volume_target_contents(RttCache& cache, bool invalidate_ds,
                                            const VolumeSlotLoad& load, SubmissionBatch* batch) {
    std::vector<uint8_t> texels;
    const VkFormat format = prosper::test::backend_color_format(load.guest_format);
    if (!load.base || !load.shape.proven()) return texels;
    const Held held = renderer_holds(load, format);
    if (held == Held::View) return texels;
    // Slices beside the view that it does hold mean an earlier pass started without memory, because
    // memory was not current: nothing has made it so since. With none left, a write may have ended a
    // version of which memory saw nothing.
    const char* why = held == Held::Some
                          ? "the renderer holds other slices of it"
                          : bring_volume_memory_current(cache, invalidate_ds, load.base,
                                                        load.shape.physical_bytes, batch);
    if (!why) why = read_volume(load, format, texels);
    if (why) {
        static std::atomic<uint32_t> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 32)
            std::fprintf(stderr,
                         "[render-volume] target 0x%llx %ux%ux%u starts from its clear colour, not "
                         "from what memory holds: %s\n",
                         static_cast<unsigned long long>(load.base), load.shape.layout.width,
                         load.shape.layout.height, load.shape.layout.depth, why);
    }
    return texels;
}

}   // namespace prosper::frontend::submit_renderer
