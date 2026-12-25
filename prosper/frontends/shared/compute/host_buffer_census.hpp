#pragma once

#include "diagnostics/exit_census.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

// Which guest buffers draws copy on the CPU, worst first: the buffer counterpart of
// host_image_census.hpp. The perf capture's "buffer copy" says how much time it takes; this names
// the buffers, because a few large ones are usually most of it.
namespace prosper::frontend {

struct HostBufferCensus {
    static constexpr size_t kMaxRows = 4096, kShown = 16;
    static constexpr uint64_t kMinBytes =
        uint64_t{64} * 1024;   // smaller copies are counted together
    struct Row {
        uint64_t count = 0, bytes = 0, largest = 0;
    };
    std::mutex mutex;
    std::unordered_map<uint64_t, Row> rows;   // guest address, 0 = host-prepared words
    Row rest;                                 // small copies, and what is beyond kMaxRows

    void note(uint64_t address, uint64_t bytes) {
        const std::lock_guard<std::mutex> lock(mutex);
        Row* row = &rest;
        if (bytes >= kMinBytes) {
            const auto found = rows.find(address);
            if (found != rows.end())
                row = &found->second;
            else if (rows.size() < kMaxRows)
                row = &rows[address];
        }
        ++row->count;
        row->bytes += bytes;
        row->largest = std::max(row->largest, bytes);
    }

    bool report() {
        std::vector<std::pair<uint64_t, Row>> sorted;
        Row all;
        {
            const std::lock_guard<std::mutex> lock(mutex);
            sorted.assign(rows.begin(), rows.end());
            all = rest;
        }
        const uint64_t small = all.bytes;
        for (const auto& [address, row] : sorted) {
            all.count += row.count;
            all.bytes += row.bytes;
        }
        if (!all.count) return false;
        std::ranges::sort(
            sorted, [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
        constexpr double kMiB = 1024.0 * 1024.0;
        std::fprintf(stderr,
                     "[host-buffers] draws copied %llu buffers on the CPU, %.0f MiB (%.0f MiB of "
                     "it small ones), %zu distinct large; worst first:\n",
                     static_cast<unsigned long long>(all.count),
                     static_cast<double>(all.bytes) / kMiB, static_cast<double>(small) / kMiB,
                     sorted.size());
        for (size_t i = 0; i < std::min(sorted.size(), kShown); ++i) {
            const auto& [address, row] = sorted[i];
            std::fprintf(stderr, "[host-buffers]   addr=0x%llx largest=%llu times=%llu MiB=%.0f\n",
                         static_cast<unsigned long long>(address),
                         static_cast<unsigned long long>(row.largest),
                         static_cast<unsigned long long>(row.count),
                         static_cast<double>(row.bytes) / kMiB);
        }
        return true;
    }
};

// Never destroyed: the report runs at exit (storage_materialize_census.hpp has the reason).
inline HostBufferCensus& host_buffer_census() {
    static HostBufferCensus* census = [] {
        prosper::diagnostics::register_census("PROSPER_NO_HOST_BUFFER_CENSUS",
                                              [] { return host_buffer_census().report(); });
        return new HostBufferCensus();
    }();
    return *census;
}

}   // namespace prosper::frontend
