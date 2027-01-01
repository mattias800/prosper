// compute_wait_census.hpp -- how much of the time spent waiting for a dispatch to finish was spent on
// one whose results the CPU never touches.
//
// Dispatches of the first two groups leave their results where the next GPU work finds them, so they
// run back to back; the last line says how often something waited for one after all
// (docs/performance/PIPELINED_SUBMISSION_DESIGN_NOTE.md).
#pragma once
#include "diagnostics/exit_census.hpp"
#include "host/memory/gpu_completion.hpp"
#include "shared/live/compute_image_result.hpp"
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

// The first thing that made the CPU wait for a dispatch, and the binding it is about.
struct WhyWaited {
    std::string_view text;   // a literal; empty: nothing did
    uint32_t binding = 0;
    uint64_t bytes = 0;
    explicit operator bool() const { return !text.empty(); }
};

// Why the rest of a dispatch has to wait for the GPU, as far as its results go; empty: it does not.
inline WhyWaited why_results_need_a_wait(const std::vector<BoundBuffer>& buffers,
                                         const std::vector<BoundImage>& images) {
    for (const BoundBuffer& buffer : buffers)
        if (buffer.writable && buffer.alias_of == SIZE_MAX && !buffer.in_place)
            return {buffer.why_copied ? buffer.why_copied : "a copied buffer",
                    buffer.resource ? buffer.resource->binding : 0u, buffer.bytes};
    for (const BoundImage& image : images) {
        if (!image.storage_writeback || image.alias_of != SIZE_MAX || image.imported) continue;
        const gpu::ShaderResource& r = *image.resource;
        const auto because = [&](std::string_view text) {
            return WhyWaited{text, image.binding, image.guest_bytes};
        };
        gpu::LiveTargetPixelFormat format{};
        if (!image.retile_buffer && !image.tail_store) return because("the CPU stores this image");
        if (image.storage_write_mask) return because("parts of this image are stored");
        if (r.host_data || !r.gpu_addr) return because("this image is not in guest memory");
        if (image.tail_store ? image.overlaps_other_output
                             : image.final_output_conflict || image.prior_output_conflict)
            return because("another output overlaps this image");
        if (!image.mirror_destination_recorded && !image.mirror_result_to_imported &&
            renderer_takes_cpu_snapshot(image, r, format))
            return because("the renderer's target gets a copy of this image by the CPU");
        if (image.retile_buffer && (r.gpu_addr | image.guest_bytes) & 0xfffu)
            return because("this image does not fill its pages");
    }
    return {};
}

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

    struct Reason {
        uint64_t dispatches = 0, nanoseconds = 0, bytes = 0;
        uint32_t binding = 0;
    };
    std::map<std::pair<uint64_t, std::string_view>, Reason> reasons;   // by program too
    std::mutex reasons_mutex;

    void add(DispatchResult kind, std::chrono::nanoseconds waited, uint64_t program,
             const WhyWaited& why) {
        Row& row = rows[static_cast<size_t>(kind)];
        row.dispatches.fetch_add(1, std::memory_order_relaxed);
        row.nanoseconds.fetch_add(static_cast<uint64_t>(waited.count()), std::memory_order_relaxed);
        if (!why) return;
        const std::scoped_lock lock(reasons_mutex);
        Reason& reason = reasons[{program, why.text}];
        ++reason.dispatches;
        reason.nanoseconds += static_cast<uint64_t>(waited.count());
        reason.bytes = why.bytes;
        reason.binding = why.binding;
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
        std::vector<std::pair<std::pair<uint64_t, std::string_view>, Reason>> costly(reasons.begin(),
                                                                                     reasons.end());
        std::ranges::sort(costly, std::ranges::greater{},
                          [](const auto& row) { return row.second.nanoseconds; });
        for (size_t i = 0; i < std::min<size_t>(costly.size(), 16); ++i) {
            const auto& [key, row] = costly[i];
            std::fprintf(
                stderr,
                "[compute-waits]   program 0x%llx: %llu dispatches, %.2f s, for binding %u "
                "(%llu bytes): %.*s\n",
                static_cast<unsigned long long>(key.first),
                static_cast<unsigned long long>(row.dispatches),
                static_cast<double>(row.nanoseconds) / 1e9, row.binding,
                static_cast<unsigned long long>(row.bytes), static_cast<int>(key.second.size()),
                key.second.data());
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
