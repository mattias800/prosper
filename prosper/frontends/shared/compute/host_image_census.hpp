#pragma once

#include "diagnostics/exit_census.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <atomic>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

// Which guest images are prepared or stored back on the CPU, for compute dispatches and for draws,
// and why the image cache did not answer. The totals of [storage-materialize] and
// [transfer-pressure] say how much; this names the surfaces, worst first, because one or two of them
// are usually the whole amount.
namespace prosper::frontend {

// Images whose texels the GPU read out of guest tiling, by where the tiled bytes were.
struct GpuDetileCounters {
    std::atomic<uint64_t> kept{0};   // an earlier result that never went back to guest memory
    std::atomic<uint64_t> in_place{0};   // the guest's own pages
    std::atomic<uint64_t> copied{0};   // a copy of them
    std::atomic<uint64_t> changing_textures{0};   // of draws, in place, instead of kept texels
    std::atomic<uint64_t> volumes_lent{0};   // volumes a pass adds to, taken from a compute image
    std::atomic<uint64_t> linear{0};   // linear images, copied from guest memory as they are
    uint64_t total() const { return kept + in_place + copied; }
};
inline GpuDetileCounters& gpu_detile_counters() {
    static GpuDetileCounters counters;
    return counters;
}

struct HostImageCensus {
    static constexpr size_t kMaxRows = 4096, kShown = 24;
    // What was done, address, width, height, depth, format, tile mode, reason.
    using Key = std::tuple<const char*, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           const char*>;
    struct Row {
        uint64_t count = 0, bytes = 0;
    };
    std::mutex mutex;
    std::map<Key, Row> rows;
    Row rest;   // beyond kMaxRows

    // `what` and `reason` are string literals.
    void note(const char* what, const prosper::gpu::ShaderResource& r, uint64_t bytes,
              const char* reason) {
        const Key key{what,
                      r.gpu_addr,
                      r.width,
                      r.height,
                      r.depth,
                      static_cast<uint32_t>(r.format),
                      static_cast<uint32_t>(r.tile_mode),
                      reason};
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = rows.find(key);
        Row& row = found != rows.end() ? found->second : rows.size() < kMaxRows ? rows[key] : rest;
        ++row.count;
        row.bytes += bytes;
    }

    bool report() {
        std::vector<std::pair<Key, Row>> sorted;
        Row all = rest;
        {
            std::lock_guard<std::mutex> lock(mutex);
            sorted.assign(rows.begin(), rows.end());
        }
        if (sorted.empty()) return false;
        for (const auto& [key, row] : sorted) {
            all.count += row.count;
            all.bytes += row.bytes;
        }
        std::ranges::sort(
            sorted, [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
        constexpr double kMiB = 1024.0 * 1024.0;
        const auto& detiled = gpu_detile_counters();
        std::fprintf(
            stderr,
            "[host-images] the GPU read %llu images out of guest tiling: %llu from earlier "
            "results, %llu in place, %llu from a copy; %llu linear images; %llu changing textures "
            "of draws in place; "
            "%llu volumes copied from compute images\n",
            static_cast<unsigned long long>(detiled.total()),
            static_cast<unsigned long long>(detiled.kept.load()),
            static_cast<unsigned long long>(detiled.in_place.load()),
            static_cast<unsigned long long>(detiled.copied.load()),
            static_cast<unsigned long long>(detiled.linear.load()),
            static_cast<unsigned long long>(detiled.changing_textures.load()),
            static_cast<unsigned long long>(detiled.volumes_lent.load()));
        std::fprintf(stderr,
                     "[host-images] %llu guest images were prepared or stored on the CPU, "
                     "%.0f MiB, %zu distinct; worst first:\n",
                     static_cast<unsigned long long>(all.count),
                     static_cast<double>(all.bytes) / kMiB, sorted.size());
        for (size_t i = 0; i < std::min(sorted.size(), kShown); ++i) {
            const auto& [what, addr, w, h, d, format, tile, reason] = sorted[i].first;
            const Row& row = sorted[i].second;
            std::fprintf(stderr,
                         "[host-images]   %s addr=0x%llx %ux%ux%u format=%u tile=%u times=%llu "
                         "MiB=%.0f reason=%s\n",
                         what, static_cast<unsigned long long>(addr), w, h, d, format, tile,
                         static_cast<unsigned long long>(row.count),
                         static_cast<double>(row.bytes) / kMiB, reason);
        }
        return true;
    }
};

// Never destroyed: the report runs at exit (storage_materialize_census.hpp has the reason).
inline HostImageCensus& host_image_census() {
    static HostImageCensus* census = [] {
        prosper::diagnostics::register_census("PROSPER_NO_HOST_IMAGE_CENSUS",
                                              [] { return host_image_census().report(); });
        return new HostImageCensus();
    }();
    return *census;
}

}   // namespace prosper::frontend
