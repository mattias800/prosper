#include "gpu/execute/draw_realization_pool.hpp"

#include <algorithm>
#include <cstdlib>

namespace prosper::gpu {
namespace {

static void remember_error(const std::shared_ptr<DrawRealizationBatch>& batch) {
    std::lock_guard lock(batch->error_mutex);
    if (!batch->error) batch->error = std::current_exception();
}

static void run_participant(const std::shared_ptr<DrawRealizationBatch>& batch,
                            size_t measurement_slot) {
    bool began = false;
    try {
        if (batch->begin) batch->begin(batch->context, measurement_slot);
        began = true;
        constexpr size_t kGrain = 4;
        for (;;) {
            const size_t first = batch->next.fetch_add(kGrain, std::memory_order_relaxed);
            if (first >= batch->count) break;
            const size_t last = std::min(first + kGrain, batch->count);
            for (size_t draw = first; draw < last; ++draw)
                batch->draw(batch->context, draw, measurement_slot);
        }
    } catch (...) { remember_error(batch); }
    if (began && batch->end) {
        try {
            batch->end(batch->context, measurement_slot);
        } catch (...) { remember_error(batch); }
    }
}

// A worker's measurement slot in the batch, or 0 when there is nothing left for it to do.
static size_t join_batch(DrawRealizationBatch& batch) {
    const std::lock_guard lock(batch.workers_mutex);
    if (batch.joined == batch.most_workers ||
        batch.next.load(std::memory_order_relaxed) >= batch.count)
        return 0;
    ++batch.inside;
    return ++batch.joined;
}

static void leave_batch(DrawRealizationBatch& batch) {
    const std::lock_guard lock(batch.workers_mutex);
    if (--batch.inside == 0) batch.workers_left.notify_one();
}

}   // namespace

DrawRealizationPool::DrawRealizationPool(size_t workers) {
    workers_.reserve(workers);
    try {
        for (size_t i = 0; i < workers; ++i) workers_.emplace_back([this] { worker_main(); });
    } catch (...) {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
            ++generation_;
        }
        work_cv_.notify_all();
        for (auto& worker : workers_)
            if (worker.joinable()) worker.join();
        throw;
    }
}

DrawRealizationPool::~DrawRealizationPool() {
    std::lock_guard run_lock(run_mutex_);
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        ++generation_;
    }
    work_cv_.notify_all();
    for (auto& worker : workers_)
        if (worker.joinable()) worker.join();
}

void DrawRealizationPool::run(const std::shared_ptr<DrawRealizationBatch>& batch,
                              size_t workers_to_use) {
    std::lock_guard run_lock(run_mutex_);
    batch->most_workers = std::min(workers_to_use, workers_.size());
    {
        std::lock_guard lock(mutex_);
        active_ = batch;
        ++generation_;
    }
    work_cv_.notify_all();

    run_participant(batch, 0);
    {
        std::unique_lock lock(batch->workers_mutex);
        batch->most_workers = batch->joined;   // nobody joins any more, also if a draw threw here
        batch->workers_left.wait(lock, [&] { return batch->inside == 0; });
    }
    // Do not retain the caller-owned context through the process-lifetime pool. A worker that
    // woke for this generation but did not join may still hold its own shared batch reference;
    // clearing the pool reference is safe after every worker that joined has left.
    {
        std::lock_guard lock(mutex_);
        if (active_ == batch) active_.reset();
    }
    if (batch->error) std::rethrow_exception(batch->error);
}

void DrawRealizationPool::worker_main() {
    uint64_t seen_generation = 0;
    for (;;) {
        std::shared_ptr<DrawRealizationBatch> batch;
        {
            std::unique_lock lock(mutex_);
            work_cv_.wait(lock, [&] { return stopping_ || generation_ != seen_generation; });
            if (stopping_) return;
            seen_generation = generation_;
            batch = active_;
        }
        const size_t slot = batch ? join_batch(*batch) : 0;
        if (!slot) continue;
        run_participant(batch, slot);
        leave_batch(*batch);
    }
}

size_t configured_draw_realization_threads() {
    static const size_t threads = [] {
        const unsigned hardware = std::thread::hardware_concurrency();
        // Up to eight, and half of the hardware threads beyond that: in a scene of 2,100 draws a
        // submit, sixteen instead of eight on 32 threads gave 3.7 % more pictures.
        size_t result = std::min<size_t>(hardware ? hardware : 4u, 8u);
        result = std::max(result, std::min<size_t>(hardware / 2u, 16u));
        // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing writes the environment while draws run
        if (const char* value = std::getenv("PROSPER_DRAW_REALIZE_THREADS")) {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(value, &end, 10);
            if (end != value && *end == '\0') result = std::clamp<size_t>(parsed, 1u, 32u);
        }
        return std::max<size_t>(result, 1u);
    }();
    return threads;
}

size_t parallel_draw_minimum() {
    static const size_t minimum = [] {
        size_t result = 32;
        // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing writes the environment while draws run
        if (const char* value = std::getenv("PROSPER_DRAW_REALIZE_MIN_DRAWS")) {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(value, &end, 10);
            if (end != value && *end == '\0') result = std::clamp<size_t>(parsed, 2u, 4096u);
        }
        return result;
    }();
    return minimum;
}

bool parallel_draw_diagnostic_active(bool log) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing writes the environment while draws run
    if (log || std::getenv("PROSPER_SERIAL_DRAW_REALIZE")) return true;
    static constexpr const char* diagnostics[] = {
        "PROSPER_RTLOG",
        "PROSPER_INTERPLOG",
        "PROSPER_RESDUMP",
        "PROSPER_DYNTRACE_FAIL",
        "PROSPER_DRAWDIAG",
        "PROSPER_ONLY_ATLAS",
        "PROSPER_CAPTION_DIAG",
        "PROSPER_VS_DUMP",
        "PROSPER_SHADER_DUMP",
        "PROSPER_SHADER_DUMP_SUCCESS",
        "PROSPER_DRAWLOG",
        "PROSPER_DBG",
        "PROSPER_STAGE_FOLD_PROFILE",
        "PROSPER_DESCRIPTOR_VALIDATE",
        "PROSPER_NO_SHADER_CACHE",
        // PROSPER_TEXCONTENT queries is_live_render_target(), and that callback is NOT a pure read:
        // it begins with drain_guest_gpu_writes(), which steals the pending guest-write queue and
        // mutates an unsynchronised map. Calling it from parallel realization workers is undefined
        // behaviour AND perturbs the cache state the diagnostic exists to report. Serialising is the
        // whole reason this list exists.
        "PROSPER_TEXCONTENT",
    };
    for (const char* name : diagnostics)
        // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing writes the environment while draws run
        if (std::getenv(name)) return true;
    return false;
}

DrawRealizationPool& draw_realization_pool() {
    static DrawRealizationPool pool(configured_draw_realization_threads() - 1);
    return pool;
}

}   // namespace prosper::gpu
