// Bytes of guest memory for a GPU copy, where the renderer may hold a newer version of them.
#pragma once

#include "gpu/execute/renderer_volume_publication.hpp"
#include "shared/live/layer_writeback.hpp"
#include "shared/live/live_renderer_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <vector>

namespace prosper::frontend {

struct Drawn {
    uint64_t base;
    RttSurf* surface;
    LayerBytes range;
};

// Whether a copy of these bytes is of this target. One without a watch may be a dead one, and then a
// copy that starts before it or ends behind it is of something else.
inline bool copies_target(const RttSurf& surface, const LayerBytes& range, uint64_t addr,
                          uint32_t bytes) {
    return surface.drawn->since_drawn ||
           (addr >= range.begin && addr + bytes <= range.begin + range.bytes);
}

// Guest memory with these targets laid over it, in the order they were drawn. Memory itself stays as
// it is: a target may be a dead one whose bytes the game has since reused.
inline prosper::gpu::LiveTargetByteReadResult read_drawn_bytes(std::vector<Drawn>& targets,
                                                               uint64_t addr, uint32_t bytes,
                                                               std::vector<uint8_t>& output) {
    using Result = prosper::gpu::LiveTargetByteReadResult;
    std::ranges::sort(targets, {}, [](const Drawn& t) { return t.surface->drawn->number; });
    if (!prosper::gpu::guest_readable(addr, bytes)) return Result::InvalidRange;
    const auto* memory = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(addr));
    output.assign(memory, memory + bytes);
    std::vector<uint8_t> texels;
    std::vector<uint8_t> block;
    bool missing = false;   // the whole copy is of a target that cannot give its bytes
    for (const Drawn& target : targets) {
        const auto& [base, surface, range] = target;
        const bool whole = addr >= range.begin && addr + bytes <= range.begin + range.bytes;
        if (const char* why_not = guest_texels(base, *surface, texels, nullptr, true)) {
            missing |= whole;
            static std::set<uint64_t> reported;
            if (reported.size() < 64u && reported.insert(base).second)
                std::fprintf(stderr, "[render-copy] a copy reads target 0x%llx %ux%u, but %s: %s\n",
                             static_cast<unsigned long long>(base), surface->w, surface->h, why_not,
                             whole ? "the copy is dropped" : "it gets guest memory there");
            continue;
        }
        if (whole) missing = false;
        const uint64_t begin = std::max(addr, range.begin);
        const uint64_t size = std::min(addr + bytes, range.begin + range.bytes) - begin;
        uint8_t* const copied = output.data() + (begin - addr);
        block.assign(range.bytes, 0);
        uint8_t* const drawn = block.data() + (begin - range.begin);
        std::memcpy(drawn, copied, size);   // what lies between the texels stays
        lay_out_as_guest(block.data(), block.size(), texels, surface->guest_layout);
        std::memcpy(copied, drawn, size);
    }
    return missing ? Result::InvalidRange : Result::Success;
}

inline VkFormat kept_format(const RttSurf& surface) {
    return prosper::test::backend_color_format(surface.format);
}
inline uint64_t flat_texel_bytes(VkFormat format) {
    return prosper::test::backend_color_bytes_per_pixel(format);
}

// Whether this target may have newer bytes for that memory than guest memory has.
inline bool may_hold_bytes(uint64_t base, const RttSurf& surface, uint64_t addr, uint32_t bytes) {
    if (surface.volume_depth) return unpublished_volume_blocks_read(base, surface, addr, bytes);
    if (surface.written_back) return false;
    if (surface.drawn && surface.guest_layout.block) {
        const LayerBytes range = layer_guest_bytes(surface.guest_layout);
        return !surface.guest_memory_current &&
               live_rtt_ranges_overlap(range.begin, range.bytes, addr, bytes);
    }
    return live_rtt_ranges_overlap(
        base, uint64_t{surface.w} * surface.h * flat_texel_bytes(kept_format(surface)), addr,
        bytes);
}

// `drain` applies the queued guest writes to the cache; writing a volume back queues one.
// NotFound: guest memory is current. InvalidRange: it is not, and the renderer cannot give the bytes.
template <typename Drain>
prosper::gpu::LiveTargetByteReadResult
read_target_bytes(RttCache& cache, uint64_t addr, uint32_t bytes, std::vector<uint8_t>& output,
                  const Drain& drain) {
    using Result = prosper::gpu::LiveTargetByteReadResult;
    drain();
    if (!addr || !bytes) return Result::InvalidRange;
    // Copies of other memory do not wait for the drawing that was submitted.
    if (std::ranges::any_of(cache, [&](const auto& target) {
            return may_hold_bytes(target.first, target.second, addr, bytes);
        })) {
        prosper::gpu::retire_submitted_work(prosper::gpu::RetireReason::DmaCopy);
        drain();
    }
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
    std::vector<Drawn> drawn;
    for (auto& [base, surface] : cache) {
        // A volume's claim was judged above, and its slice 0 is no guest image.
        if (surface.volume_depth) continue;
        if (surface.drawn && surface.guest_layout.block) {
            const LayerBytes range = layer_guest_bytes(surface.guest_layout);
            if (!live_rtt_ranges_overlap(range.begin, range.bytes, addr, bytes)) continue;
            // The memory of a target that is gone belongs to whatever the game put there.
            surface.written_back |= surface.drawn->overwritten_by_game();
            if (!surface.written_back && !surface.guest_memory_current &&
                copies_target(surface, range, addr, bytes))
                drawn.push_back({base, &surface, range});
            continue;
        }
        if (addr < base || surface.written_back) continue;
        if (!surface.w || !surface.h) {
            if (addr == base) return Result::InvalidRange;
            continue;
        }
        const VkFormat format = kept_format(surface);
        const uint64_t bpp = flat_texel_bytes(format);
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
    return drawn.empty() ? Result::NotFound : read_drawn_bytes(drawn, addr, bytes, output);
}

}   // namespace prosper::frontend
