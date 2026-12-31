// small_target_writeback.hpp -- images of a few texels that the game's own code reads.
//
// Unreal Engine 4 draws nine numbers that describe the light of the sky into a 9x1 target and reads
// them on the CPU once the GPU is done. The renderer keeps targets to itself, so Kena read zeroes
// and had no light in its shadows. Nothing says which targets a game will read, but results for the
// CPU are small, so those that are go to guest memory when their submission has been drawn.
#pragma once

#include "shared/live/layer_writeback.hpp"
#include "shared/live/live_compute.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <set>
#include <span>
#include <vector>

namespace prosper::frontend {

inline constexpr uint64_t kSmallTargetTexels = 256;

inline void report_small_target(uint64_t base, const RttSurf& surface, const char* why_not) {
    static std::set<uint64_t> reported;
    if (reported.size() >= 32u || !reported.insert(base).second) return;
    std::fprintf(stderr, "[small-target] 0x%llx %ux%u: %s%s\n",
                 static_cast<unsigned long long>(base), surface.w, surface.h,
                 why_not ? "NOT written to guest memory, a CPU read there is stale: "
                         : "written to guest memory for the CPU",
                 why_not ? why_not : "");
}

// One copy for each texel, to where the guest keeps it, counted from the start of `block_bytes`.
inline std::vector<VkBufferImageCopy>
copies_of_texels(const prosper::gpu::TargetGuestLayout& layout, uint64_t block_bytes) {
    const uint32_t bpt = layout.bytes_per_texel;
    const uint32_t count = layout.width * layout.height;
    // One byte of the number of each texel at a time, laid out as the texels are, says where it went.
    auto number_at = std::vector<uint32_t>(block_bytes / bpt, 0);
    for (uint32_t byte = 0; byte < 2; ++byte) {
        std::vector<uint8_t> texels(size_t{count} * bpt), block(block_bytes);
        for (uint32_t i = 0; i < count; ++i)
            texels[size_t{i} * bpt] = static_cast<uint8_t>((i + 1) >> (8 * byte));
        lay_out_as_guest(block.data(), block_bytes, texels, layout);
        for (size_t at = 0; at < number_at.size(); ++at)
            number_at[at] |= uint32_t{block[at * bpt]} << (8 * byte);
    }
    std::vector<VkBufferImageCopy> copies;
    for (size_t at = 0; at < number_at.size(); ++at) {
        if (!number_at[at]) continue;
        const uint32_t i = number_at[at] - 1;
        VkBufferImageCopy copy{};
        copy.bufferOffset = at * bpt;
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageOffset = {static_cast<int32_t>(i % layout.width),
                            static_cast<int32_t>(i / layout.width), 0};
        copy.imageExtent = {1, 1, 1};
        copies.push_back(copy);
    }
    return copies;
}

// For tests.
inline std::atomic<uint64_t>& small_targets_written_by_gpu() {
    static std::atomic<uint64_t> count{0};
    return count;
}

// The GPU writes the target to guest memory itself, and labels of the submission wait for that. False:
// nothing was done, and the CPU has to wait for the GPU and write.
inline bool small_target_written_by_gpu(const RttCache& cache, uint64_t base, RttSurf& surface,
                                        const LayerBytes& range) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): launch-environment read; no concurrent edits.
    if (PROSPER_ENV_ON("PROSPER_SMALL_TARGETS_BY_CPU") ||
        !prosper::gpu::numbered_graphics_may_run_on())
        return false;
    const prosper::gpu::TargetGuestLayout& layout = surface.guest_layout;
    const VkFormat format = host_format(surface);
    if (!surface.gpu_valid || surface.rgba || surface.has_uniform_color ||
        surface.w != layout.width || surface.h != layout.height ||
        guest_format_is_swapped_integer(surface, format) ||
        !live_target_holds_guest_bits(surface.guest_format, format) ||
        live_target_component_order_bgra(surface.guest_format, format) ||
        color_texel_bytes(format) != layout.bytes_per_texel)
        return false;
    prosper::test::PersistentColorTargetImage* const target =
        prosper::test::find_persistent_color_target(base, surface.w, surface.h, format);
    if (!target || !target->image || target->layout == VK_IMAGE_LAYOUT_UNDEFINED) return false;
    const std::vector<VkBufferImageCopy> copies = copies_of_texels(layout, range.bytes);
    if (copies.size() != size_t{layout.width} * layout.height) return false;
    const std::vector<DrawnTarget*> clean = clean_watches_of_tail(cache, surface);
    prosper::host::guest_write_watch_notify_host_write(range.begin, range.bytes);
    if (!prosper::gpu::guest_writable(range.begin, static_cast<uint32_t>(range.bytes)) ||
        !store_image_in_guest_memory(target->image, target->layout, range.begin, range.bytes,
                                     copies))
        return false;
    target->last_use = ++prosper::test::persistent_color_target_generation();
    note_layer_written(surface, range, clean);
    small_targets_written_by_gpu().fetch_add(1, std::memory_order_relaxed);
    return true;
}

// `drawn` are the targets of the submission. One layer of several is written when it is read
// (write_back_layers), and a captured frame has no guest memory of its own.
inline void write_back_small_targets(RttCache& cache, std::span<const uint64_t> drawn) {
    const auto begin = std::chrono::steady_clock::now();
    uint32_t written = 0;
    std::set<uint64_t> seen;
    for (const uint64_t base : drawn) {
        const auto entry = cache.find(base);
        if (entry == cache.end() || !seen.insert(base).second) continue;
        RttSurf& surface = entry->second;
        if (surface.guest_layout.one_of_several || !may_be_written_back(surface) ||
            uint64_t{surface.w} * surface.h > kSmallTargetTexels)
            continue;
        const LayerBytes range = layer_guest_bytes(surface.guest_layout);
        if (!range.bytes) continue;
        const char* why_not = why_memory_keeps_its_bytes(cache, surface, range);
        if (!why_not && !small_target_written_by_gpu(cache, base, surface, range))
            why_not = write_back_layer(cache, base, surface, range, nullptr);
        written += why_not ? 0u : 1u;
        report_small_target(base, surface, why_not);
    }
    if (!written) return;
    guest_gpu_write_drain_epoch().fetch_add(1, std::memory_order_relaxed);
    // Each may be a wait for the GPU, so what they cost has to be in sight.
    static uint64_t total = 0;
    static double milliseconds = 0;
    const uint64_t before = total;
    total += written;
    milliseconds +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    if (std::bit_width(before) != std::bit_width(total) && total >= 64u)
        std::fprintf(stderr, "[small-target] %llu written to guest memory in %.0f ms so far\n",
                     static_cast<unsigned long long>(total), milliseconds);
}

}   // namespace prosper::frontend
