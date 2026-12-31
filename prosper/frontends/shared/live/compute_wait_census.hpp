// compute_wait_census.hpp -- how much of the time spent waiting for a dispatch to finish was spent on
// one whose results the CPU never touches.
//
// Dispatches of the first two groups leave their results where the next GPU work finds them, so they
// run back to back; the last line says how often something waited for one after all
// (docs/performance/PIPELINED_SUBMISSION_DESIGN_NOTE.md).
#pragma once
#include "diagnostics/exit_census.hpp"
#include "host/memory/gpu_completion.hpp"
#include "shared/live/live_compute_bound_resources.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

namespace prosper::frontend {

enum class DispatchResult : uint8_t {
    InPlace,   // only guest memory bound as it is, or images the renderer owns
    KeptOnGpu,   // also images whose guest bytes wait in a buffer until somebody reads them
    Compared,   // the GPU says whether anything changed, and the CPU acts on it
    BufferCopy,   // an output buffer that is copied back
    ImageCopy,   // an image that is stored back on the CPU
    Count
};

inline DispatchResult dispatch_result_kind(const std::vector<BoundBuffer>& buffers,
                                           const std::vector<BoundImage>& images, bool compares) {
    DispatchResult kind = DispatchResult::InPlace;
    const auto at_least = [&](DispatchResult other) { kind = std::max(kind, other); };
    for (const BoundImage& image : images)
        if (image.storage_writeback && image.alias_of == SIZE_MAX && !image.imported)
            at_least(image.tail_store ? DispatchResult::InPlace
                     : image.retile_buffer && !image.storage_write_mask
                         ? DispatchResult::KeptOnGpu
                         : DispatchResult::ImageCopy);
    for (const BoundBuffer& buffer : buffers)
        if (buffer.writable && buffer.alias_of == SIZE_MAX && !buffer.in_place)
            at_least(DispatchResult::BufferCopy);
    if (compares) at_least(DispatchResult::Compared);
    return kind;
}

struct ComputeWaitCensus {
    struct Row {
        std::atomic<uint64_t> dispatches{0}, nanoseconds{0};
    };
    std::array<Row, static_cast<size_t>(DispatchResult::Count)> rows;

    // The programs whose copied buffers cost a wait, by the first of these buffers.
    struct Copied {
        uint64_t dispatches = 0, nanoseconds = 0, bytes = 0;
        uint32_t binding = 0;
    };
    std::map<std::pair<uint64_t, std::string_view>, Copied> copied;   // by program and reason
    std::mutex copied_mutex;

    void add_copied(std::chrono::nanoseconds waited, uint64_t program,
                    const std::vector<BoundBuffer>& buffers) {
        const auto first = std::ranges::find_if(buffers, [](const BoundBuffer& buffer) {
            return buffer.writable && buffer.alias_of == SIZE_MAX && !buffer.in_place;
        });
        if (first == buffers.end()) return;
        const std::scoped_lock lock(copied_mutex);
        Copied& row = copied[{program, first->why_copied}];
        ++row.dispatches;
        row.nanoseconds += static_cast<uint64_t>(waited.count());
        row.bytes = first->bytes;
        row.binding = first->resource ? first->resource->binding : 0u;
    }

    void add(DispatchResult kind, std::chrono::nanoseconds waited, uint64_t program,
             const std::vector<BoundBuffer>& buffers) {
        if (kind == DispatchResult::BufferCopy) add_copied(waited, program, buffers);
        Row& row = rows[static_cast<size_t>(kind)];
        row.dispatches.fetch_add(1, std::memory_order_relaxed);
        row.nanoseconds.fetch_add(static_cast<uint64_t>(waited.count()), std::memory_order_relaxed);
    }
    std::atomic<uint64_t> chained{0};
    void add_chained() { chained.fetch_add(1, std::memory_order_relaxed); }

    void print() const {
        static constexpr std::array names{"in place", "kept on the GPU", "compared on the GPU",
                                          "a buffer copied back", "an image stored by the CPU"};
        for (size_t i = 0; i < rows.size(); ++i)
            if (const uint64_t n = rows[i].dispatches.load(std::memory_order_relaxed))
                std::fprintf(stderr, "[compute-waits] %llu dispatches, %.1f s: %s\n",
                             static_cast<unsigned long long>(n),
                             static_cast<double>(rows[i].nanoseconds.load()) / 1e9, names[i]);
        std::vector<std::pair<std::pair<uint64_t, std::string_view>, Copied>> costly(copied.begin(),
                                                                                    copied.end());
        std::ranges::sort(costly, std::ranges::greater{},
                          [](const auto& row) { return row.second.nanoseconds; });
        for (size_t i = 0; i < std::min<size_t>(costly.size(), 10); ++i) {
            const auto& [key, row] = costly[i];
            std::fprintf(stderr,
                         "[compute-waits]   program 0x%llx: %llu dispatches, %.2f s, for binding %u "
                         "(%llu bytes): %.*s\n",
                         static_cast<unsigned long long>(key.first),
                         static_cast<unsigned long long>(row.dispatches),
                         static_cast<double>(row.nanoseconds) / 1e9, row.binding,
                         static_cast<unsigned long long>(row.bytes),
                         static_cast<int>(key.second.size()), key.second.data());
        }
        const uint64_t not_waited = chained.load(std::memory_order_relaxed);
        if (!not_waited) return;
        std::fprintf(stderr, "[compute-waits] %llu dispatches were not waited for. Waits later on:",
                     static_cast<unsigned long long>(not_waited));
        using Reader = host::GpuCompletionReader;
        static constexpr std::array readers{"memory written in place", "kept bytes",
                                            "kept bytes going home", "ordered operations",
                                            "labels, beside the submit thread"};
        static_assert(readers.size() == static_cast<size_t>(Reader::kCount));
        for (size_t i = 0; i < readers.size(); ++i) {
            const host::GpuCompletionWaits waits =
                host::gpu_completion_waits(static_cast<Reader>(i));
            std::fprintf(stderr, "%s %s %llu (%.1f s)", i ? "," : "", readers[i],
                         static_cast<unsigned long long>(waits.count),
                         static_cast<double>(waits.nanoseconds) / 1e9);
        }
        std::fputc('\n', stderr);
    }
};

inline ComputeWaitCensus& compute_wait_census() {
    static ComputeWaitCensus* const census = [] {
        auto* made = new ComputeWaitCensus;   // read by an exit report, so never destroyed
        prosper::diagnostics::register_census(nullptr, [made] {
            made->print();
            return true;
        });
        return made;
    }();
    return *census;
}

}   // namespace prosper::frontend
