// render_copy.h -- copies from guest memory into mapped memory that use several threads when it pays.
#pragma once

#include "diagnostics/env_cache.hpp"
#include "diagnostics/env_numeric.hpp"
#include "host/platform/shared_workers.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <thread>

namespace prosper::test {
// #3407: a 4K texture upload is a single ~33 MB memcpy into mapped staging, and it was running on
// one core while the rest of the machine idled -- 16.96% of the whole profile on Sonic Frontiers'
// intro, measured as the caller of __memmove. The compute side already had this treatment
// (parallel_compute_texels); the renderer had no threading at all.
//
// Deliberately simple: disjoint destination ranges, every worker joined before the function
// returns, so the copy is complete before the caller unmaps or submits. Small copies stay on the
// calling thread, because thread creation would cost more than the copy.
inline unsigned render_copy_configured_threads() {
    static const unsigned configured = []() -> unsigned {
        // env_numeric, not strtoul: a malformed or negative value must keep the default rather
        // than wrap. "-1" through strtoul is 32 workers, which is the opposite of what a reader
        // setting it to -1 to "turn it off" would expect.
        const char* value = PROSPER_ENV_VALUE("PROSPER_RENDER_COPY_THREADS");
        const uint64_t parsed = prosper::diag::env_u64_or_default_capped(
            "PROSPER_RENDER_COPY_THREADS", value, 0ull, 32ull, "threads");
        return static_cast<unsigned>(parsed);
    }();
    return configured;
}

inline unsigned render_copy_wanted_threads() {
    static const unsigned wanted = [] {
        const unsigned configured = render_copy_configured_threads();
        if (configured) return configured;
        const unsigned hardware = std::thread::hardware_concurrency();
        return std::min(hardware ? hardware : 4u, 8u);
    }();
    return wanted;
}

inline void parallel_render_memcpy(void* dst, const void* src, size_t bytes) {
    const unsigned configured = render_copy_configured_threads();
    // Below this the copy is not worth splitting; above it the win is real and bandwidth-bound,
    // which is why the worker count is capped rather than scaled to the core count.
    constexpr size_t kMinParallelBytes = 2u << 20;
    if (bytes < kMinParallelBytes || configured == 1) {
        std::memcpy(dst, src, bytes);
        return;
    }
    // hardware_concurrency is only a scheduling hint, and some standard libraries probe sysfs
    // on every call. Discover it once, only when an automatic parallel copy actually needs it.
    const unsigned wanted = render_copy_wanted_threads();
    const unsigned threads = static_cast<unsigned>(std::min<size_t>(wanted, bytes / (1u << 20)));
    if (threads <= 1) {
        std::memcpy(dst, src, bytes);
        return;
    }
    prosper::host::run_shared_ranges(bytes, threads, [&](size_t begin, size_t end) {
        std::memcpy(static_cast<uint8_t*>(dst) + begin, static_cast<const uint8_t*>(src) + begin,
                    end - begin);
    });
}

struct RenderCopySpan {
    void* destination = nullptr;
    const void* source = nullptr;
    size_t bytes = 0;
};

// Execute many small, independent uploads with one worker cohort. A settled Blue Prince pass
// commonly produces hundreds of gap-free unions around 250 KiB each: every individual copy is
// correctly below parallel_render_memcpy's 2 MiB threshold, but together they move about 97 MiB.
// Starting workers per union would cost more than it saves, while serializing the whole batch leaves
// the already-independent destination slices on one CPU.
//
// Callers retain every source and destination until return. Sources may overlap because they are
// read only; destinations must be disjoint and must not alias a source. Logical 1 MiB tasks split
// large spans without allocating a second task vector.
inline void parallel_render_memcpy_batch(std::span<const RenderCopySpan> spans) {
    constexpr size_t kMinParallelBytes = 2u << 20;
    constexpr size_t kTaskBytes = 1u << 20;
    size_t total_bytes = 0;
    size_t task_count = 0;
    for (const RenderCopySpan& span : spans) {
        if (!span.bytes) continue;
        const size_t span_tasks = (span.bytes - 1) / kTaskBytes + 1;
        if (total_bytes > SIZE_MAX - span.bytes || task_count > SIZE_MAX - span_tasks) {
            for (const RenderCopySpan& fallback : spans)
                parallel_render_memcpy(fallback.destination, fallback.source, fallback.bytes);
            return;
        }
        total_bytes += span.bytes;
        task_count += span_tasks;
    }
    const unsigned configured = render_copy_configured_threads();
    if (total_bytes < kMinParallelBytes || configured == 1 || task_count <= 1) {
        for (const RenderCopySpan& span : spans)
            if (span.bytes) std::memcpy(span.destination, span.source, span.bytes);
        return;
    }
    const unsigned threads = static_cast<unsigned>(
        std::min<size_t>(render_copy_wanted_threads(), total_bytes / kTaskBytes));
    if (threads <= 1) {
        for (const RenderCopySpan& span : spans)
            if (span.bytes) std::memcpy(span.destination, span.source, span.bytes);
        return;
    }

    // `threads` takers, not one per task: more of them than that is only contention for memory.
    std::atomic<size_t> next_task{0};
    prosper::host::run_shared_tasks(threads, [&](unsigned) {
        for (size_t task; (task = next_task.fetch_add(1)) < task_count;) {
            for (const RenderCopySpan& span : spans) {
                if (!span.bytes) continue;
                const size_t span_tasks = (span.bytes - 1) / kTaskBytes + 1;
                if (task >= span_tasks) {
                    task -= span_tasks;
                    continue;
                }
                const size_t offset = task * kTaskBytes;
                std::memcpy(static_cast<uint8_t*>(span.destination) + offset,
                            static_cast<const uint8_t*>(span.source) + offset,
                            std::min(kTaskBytes, span.bytes - offset));
                break;
            }
        }
    });
}
}   // namespace prosper::test
