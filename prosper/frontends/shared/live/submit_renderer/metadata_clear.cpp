#include "shared/live/submit_renderer/metadata_clear.hpp"

#include "gpu/capture/color_target_formats.hpp"
#include "gpu/diagnostics/recent_guest_writes.hpp"
#include "gpu/texture/tile.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "shared/live/live_target_format.hpp"
#include "shared/live/submit_renderer/dcc_write_content.hpp"
#include "shared/live/submit_renderer/mrt_slots.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <utility>

namespace prosper::frontend::submit_renderer {
namespace {
using Binding = prosper::gpu::DrawItem::ColorTargetBinding;

struct Plane {
    uint64_t bytes = 0;   // zero: a layout prosper does not know
    uint32_t components = 0;
};

Plane metadata_plane(const Binding& binding, uint32_t samples, VkFormat guest_format) {
    if (!binding.base || !binding.dcc_base || binding.selected_mip_depth || samples > 1) return {};
    const VkFormat format = prosper::test::backend_color_format(guest_format);
    prosper::gpu::LiveTargetPixelFormat readable{};
    const auto* row = live_target_readable_format(guest_format, format, readable)
                          ? prosper::gpu::color_target_format(readable)
                          : nullptr;
    if (!row) return {};
    return {prosper::gpu::gfx10_dcc_metadata_bytes(
                binding.width, binding.height, 1, binding.tile_mode,
                prosper::test::backend_color_bytes_per_pixel(format), true),
            row->components};
}

// Was the metadata written after `since`, and the target's own memory not since then?
bool cleared_since(const Binding& binding, const Plane& plane, uint64_t since) {
    const uint64_t cleared =
        prosper::gpu::recent_guest_write_serial(binding.dcc_base, plane.bytes, since);
    const uint64_t colour = binding.raw_snapshot_footprint_bytes
                                ? binding.raw_snapshot_footprint_bytes
                                : binding.footprint_bound_bytes;
    return cleared && colour &&
           !prosper::gpu::recent_guest_write_serial(binding.base, colour, cleared);
}

// The colour a metadata plane names when all of it is one clear code.
struct NamedClear {
    std::array<uint8_t, 4> rgba{};
    uint8_t code = 0;
};
std::optional<NamedClear> named_clear(const Binding& binding, const Plane& plane,
                                      VkFormat guest_format) {
    prosper::host::bring_guest_bytes_home(binding.dcc_base, plane.bytes,
                                          prosper::host::GuestResultReader::Graphics);
    std::vector<uint8_t> codes(plane.bytes);
    if (safe_copy(codes.data(), binding.dcc_base, codes.size()) != codes.size())
        return std::nullopt;
    NamedClear named;
    if (!uniform_clear_texel(prosper::test::backend_color_format(guest_format), {}).size ||
        !prosper::gpu::gfx10_dcc_fast_clear_rgba8(named.rgba.data(), 1, codes.data(), codes.size(),
                                                  plane.components, true))
        return std::nullopt;
    named.code = codes[0];
    return named;
}

bool same_extent(const Binding& binding, const RttSurf& surface, uint32_t render_scale) {
    return (binding.width == surface.w && binding.height == surface.h) ||
           rtt_scaled_extent_compatible(binding.width, binding.height, surface.w, surface.h,
                                        render_scale);
}
}   // namespace

void adopt_bound_dcc_planes(RttCache& cache, const std::vector<prosper::gpu::DrawItem>& items,
                            uint32_t render_scale) {
    std::array<std::pair<uint64_t, uint64_t>, prosper::gpu::kColorTargetCount> last{};
    for (const auto& item : items)
        for (uint32_t slot = 0; slot < prosper::gpu::kColorTargetCount; ++slot) {
            if (!mrt_write_mask(item, slot)) continue;
            const Binding binding = color_binding(item, slot);
            if (!binding.dcc_base || last[slot] == std::pair{binding.base, binding.dcc_base})
                continue;
            last[slot] = {binding.base, binding.dcc_base};
            const auto found = cache.find(binding.base);
            if (found == cache.end()) continue;
            RttSurf& surface = found->second;
            if (surface.volume_depth || surface.volume_guest_bytes ||
                !same_extent(binding, surface, render_scale))
                continue;
            const bool known = surface.dcc_metadata_addr == binding.dcc_base;
            if (known && surface.dcc_width == binding.width && surface.dcc_height == binding.height)
                continue;
            const Plane plane = metadata_plane(
                binding, 1u << item.ps.color_targets[slot].log2_samples, surface.guest_format);
            if (!plane.bytes) continue;
            surface.dcc_num_components = plane.components;
            surface.dcc_alpha_is_on_msb = true;
            surface.dcc_width = binding.width;
            surface.dcc_height = binding.height;
            if (known) continue;
            surface.dcc_metadata_addr = binding.dcc_base;
            surface.dcc_metadata_bytes = plane.bytes;
            surface.dcc_uniform_write_byte.reset();
            surface.dcc_guest_origins.observe(binding.dcc_base, plane.bytes);
            track_rtt_dcc_write_plane(binding.base, surface);
            // A write that only marks the texels as plain leaves the picture that was drawn.
            if (cleared_since(binding, plane, surface.written_after_guest_write) &&
                named_clear(binding, plane, surface.guest_format))
                invalidate_cpu_rtt_entry(cache, found, LiveRttGuestWriteEffect::dcc_metadata,
                                         nullptr);
        }
}

std::optional<std::array<float, 4>> unheld_target_clear(const RttCache& cache,
                                                        const Binding& binding, uint32_t samples,
                                                        VkFormat guest_format) {
    const Plane plane = metadata_plane(binding, samples, guest_format);
    if (!plane.bytes) return std::nullopt;
    // Another target may have been at this address before.
    const auto before = cache.find(binding.base);
    if (!cleared_since(binding, plane,
                       before == cache.end() ? 0 : before->second.written_after_guest_write))
        return std::nullopt;
    const auto named = named_clear(binding, plane, guest_format);
    if (!named) return std::nullopt;
    std::array<float, 4> color{};
    std::ranges::transform(named->rgba, color.begin(), [](uint8_t v) { return v ? 1.0f : 0.0f; });
    static std::set<uint8_t> reported;   // called on the render thread only
    if (reported.insert(named->code).second)
        std::fprintf(stderr,
                     "[render] target 0x%llx %ux%u, not held yet, starts from the clear 0x%02x in "
                     "its metadata 0x%llx (each code is reported once)\n",
                     static_cast<unsigned long long>(binding.base), binding.width, binding.height,
                     named->code, static_cast<unsigned long long>(binding.dcc_base));
    return color;
}

}   // namespace prosper::frontend::submit_renderer
