// The worker threads that realize draws (shader lookup, descriptor tables, index copies) in parallel,
// and the settings that decide whether a submit uses them. What may be realized together is the
// executor's decision; this file only runs a batch.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace prosper::gpu {

struct DrawRealizationBatch {
    using Callback = void (*)(void*, size_t);
    using DrawCallback = void (*)(void*, size_t, size_t);

    void* context = nullptr;
    Callback begin = nullptr;
    DrawCallback draw = nullptr;
    Callback end = nullptr;
    size_t count = 0;
    std::atomic<size_t> next{0};
    std::mutex workers_mutex;
    std::condition_variable workers_left;
    size_t most_workers = 0;   // this and the next two under workers_mutex
    size_t joined = 0;   // workers that ever took part; the n-th one owns measurement slot n
    size_t inside = 0;   // workers taking part now
    std::mutex error_mutex;
    std::exception_ptr error;
};

// One process-lifetime worker set avoids creating dozens of host threads for every guest submit.
// The pool deliberately supports one batch at a time; callers are serialized at run() even when
// independent submit threads arrive concurrently. The submit thread participates as slot zero.
// Workers join a batch while it still has draws to hand out. One that the system wakes later than that
// takes no part and is not waited for, so a batch never lasts longer than its draws.
class DrawRealizationPool {
public:
    explicit DrawRealizationPool(size_t workers);
    ~DrawRealizationPool();
    size_t worker_count() const { return workers_.size(); }
    // At most `workers_to_use` workers help. Returns when all draws are done and every worker that
    // joined has left; rethrows the first exception of the batch.
    void run(const std::shared_ptr<DrawRealizationBatch>& batch, size_t workers_to_use);

private:
    void worker_main();

    std::vector<std::thread> workers_;
    std::mutex run_mutex_;
    std::mutex mutex_;
    std::condition_variable work_cv_;
    std::shared_ptr<DrawRealizationBatch> active_;
    uint64_t generation_ = 0;
    bool stopping_ = false;
};

DrawRealizationPool& draw_realization_pool();

size_t configured_draw_realization_threads();   // PROSPER_DRAW_REALIZE_THREADS; 1 is serial
size_t parallel_draw_minimum();   // PROSPER_DRAW_REALIZE_MIN_DRAWS
// PROSPER_SERIAL_DRAW_REALIZE, or a diagnostic whose output or side effects need one draw at a time.
bool parallel_draw_diagnostic_active(bool log);

}   // namespace prosper::gpu
