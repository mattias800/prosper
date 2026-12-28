// small_target_writeback.hpp -- images of a few texels that the game's own code reads.
//
// Unreal Engine 4 draws nine numbers that describe the light of the sky into a 9x1 target and reads
// them on the CPU once the GPU is done. The renderer keeps targets to itself, so Kena read zeroes
// and had no light in its shadows. Nothing says which targets a game will read, but results for the
// CPU are small, so those that are go to guest memory when their submission has been drawn.
#pragma once

#include "shared/live/layer_writeback.hpp"

#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <set>
#include <span>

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
        if (!why_not) why_not = write_back_layer(cache, base, surface, range, nullptr);
        written += why_not ? 0u : 1u;
        report_small_target(base, surface, why_not);
    }
    if (!written) return;
    guest_gpu_write_drain_epoch().fetch_add(1, std::memory_order_relaxed);
    // Each is a wait for the GPU, so what they cost has to be in sight.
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
