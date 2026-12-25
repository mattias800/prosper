#pragma once
// How often the parallel helpers -- `parallel_compute_texels`, `parallel_rows` -- split a call, and
// into how many ranges. The ranges run on one shared set of threads (host/platform/shared_workers),
// so a large number here is dispatch volume, not thread creation.
//
// Deliberately counts per SITE. The helpers have different work gates (both skip below 512 KiB,
// but on different units), so a pooled total would average a hot site against a cold one and
// point at the wrong fix -- the same reason the pass-break census reports per reason.
//
// One line at end of run via register_exit_report (NOT std::atexit -- #3353).
// `PROSPER_NO_WORKER_SPAWN_CENSUS=1` silences it.

#include <atomic>
#include <cstdint>

namespace prosper::diagnostics {

// A named spawn site. Construct one as a function-local `static` in the helper; registration is
// one-time and the hot path is two relaxed atomic adds.
class WorkerSpawnSite {
public:
    explicit WorkerSpawnSite(const char* name) noexcept;

    // `threads` is the total worker count for this call INCLUDING the calling thread, which does
    // one chunk itself -- so `threads - 1` OS threads are created. Counting the caller keeps the
    // mean comparable to the helper's own `threads` variable.
    void note(unsigned threads, uint64_t work_bytes) noexcept {
        calls_.fetch_add(1, std::memory_order_relaxed);
        if (threads > 1) spawned_.fetch_add(threads - 1, std::memory_order_relaxed);
        work_bytes_.fetch_add(work_bytes, std::memory_order_relaxed);
    }

    const char* name() const noexcept { return name_; }
    uint64_t calls() const noexcept { return calls_.load(std::memory_order_relaxed); }
    uint64_t spawned() const noexcept { return spawned_.load(std::memory_order_relaxed); }
    uint64_t work_bytes() const noexcept { return work_bytes_.load(std::memory_order_relaxed); }

private:
    const char* name_;
    std::atomic<uint64_t> calls_{0};
    std::atomic<uint64_t> spawned_{0};
    std::atomic<uint64_t> work_bytes_{0};
};

}  // namespace prosper::diagnostics
