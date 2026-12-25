// Bytes of guest memory for a GPU copy, where the renderer may hold a newer version of them.
#pragma once

#include "gpu/execute/renderer_volume_publication.hpp"
#include "shared/live/live_renderer_internal.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace prosper::frontend {

// `drain` applies the queued guest writes to the cache; writing a volume back queues one.
// NotFound: guest memory is current. InvalidRange: it is not, and the renderer cannot give the bytes.
template <typename Drain>
prosper::gpu::LiveTargetByteReadResult
read_target_bytes(RttCache& cache, uint64_t addr, uint32_t bytes, std::vector<uint8_t>& output,
                  const Drain& drain) {
    using Result = prosper::gpu::LiveTargetByteReadResult;
    drain();
    if (!addr || !bytes) return Result::InvalidRange;
    // A 3D attachment is not in guest memory in the guest's tiled byte order, so a copy of bytes it
    // still owns would read stale ones: write it back first. Bytes that something else wrote later
    // are the copy's to read. Silent Hill 2 copies a list of streaming requests out of memory that
    // held a volume before, and a dropped copy leaves the game reading whatever was there.
    const auto blocked = [&] {
        return any_volume_target(cache, [&](uint64_t base, const RttSurf& surface) {
            return unpublished_volume_blocks_read(base, surface, addr, bytes);
        });
    };
    if (blocked()) {
        (void)prosper::gpu::publish_renderer_volumes(addr, bytes);
        drain();
        if (blocked()) return Result::InvalidRange;
    }
    for (auto& [base, surface] : cache) {
        // A volume's claim was judged above, and its slice 0 is no guest image.
        if (addr < base || surface.volume_depth) continue;
        if (!surface.w || !surface.h) {
            if (addr == base) return Result::InvalidRange;
            continue;
        }
        const VkFormat format = prosper::test::backend_color_format(surface.format);
        const uint64_t bpp = prosper::test::backend_color_bytes_per_pixel(format);
        const uint64_t pixels = static_cast<uint64_t>(surface.w) * surface.h;
        if (!bpp || pixels > UINT64_MAX / bpp) continue;
        const uint64_t target_bytes = pixels * bpp;
        const uint64_t offset = addr - base;
        if (offset >= target_bytes) continue;
        if ((!surface.rgba || surface.rgba->size() != target_bytes) && surface.has_uniform_color)
            materialize_uniform_rtt(surface);
        if ((!surface.rgba || surface.rgba->size() != target_bytes) && surface.gpu_valid) {
            std::vector<uint8_t> materialized;
            std::string error;
            if (prosper::test::readback_persistent_color_target(base, surface.w, surface.h, format,
                                                                materialized, error) &&
                materialized.size() == target_bytes) {
                surface.rgba =
                    std::make_shared<const std::vector<uint8_t>>(std::move(materialized));
            } else {
                static std::atomic<int> warned{0};
                if (warned.fetch_add(1) < 24)
                    std::fprintf(stderr,
                                 "[rtt] ordered DMA target readback failed: base=0x%llx "
                                 "extent=%ux%u error=%s\n",
                                 static_cast<unsigned long long>(base), surface.w, surface.h,
                                 error.c_str());
                return Result::InvalidRange;
            }
        }
        if (!surface.rgba || surface.rgba->size() != target_bytes || bytes > target_bytes - offset)
            return Result::InvalidRange;
        // A DMA copy reads GUEST memory: a CB_COLOR ALT target holds BGRA there, while the
        // renderer keeps it as canonical RGBA8 (#4291). Hand over the guest's order (#4686 N1).
        if (format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 &&
            live_target_component_order_bgra(surface.guest_format, format))
            copy_canonical_rgb10a2_range_swapped(surface.rgba->data(), offset, bytes, output);
        else if (bpp == 4u && (live_target_component_order_bgra(surface.guest_format, format) ||
                               guest_format_is_bgra_integer(surface.guest_format)))
            copy_canonical_rgba8_range_as_bgra(surface.rgba->data(), offset, bytes, output);
        else
            output.assign(surface.rgba->begin() + static_cast<size_t>(offset),
                          surface.rgba->begin() + static_cast<size_t>(offset + bytes));
        return Result::Success;
    }
    return Result::NotFound;
}

}   // namespace prosper::frontend
