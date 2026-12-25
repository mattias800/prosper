#include "host/platform/shared_workers.hpp"

#include "host/platform/immortal.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <system_error>
#include <thread>

namespace prosper::host {
namespace {

struct Job {
    void (*task)(void*, unsigned);
    void* ctx;
    unsigned tasks;
    std::atomic<unsigned> next{0};
    unsigned helpers = 0;   // under Workers::mutex

    void
    drain() noexcept {   // the job is on the stack of its caller, so nothing may unwind past it
        for (unsigned i = next.fetch_add(1); i < tasks; i = next.fetch_add(1)) task(ctx, i);
    }
    bool drained() const { return next.load() >= tasks; }
};

struct Workers {
    std::mutex mutex;
    std::condition_variable wanted, left;
    std::deque<Job*> jobs;

    Workers() {
        const unsigned cores = std::thread::hardware_concurrency();
        const unsigned count = std::clamp(cores ? cores - 1 : 3u, 1u, 31u);
        try {
            for (unsigned i = 0; i < count; ++i) std::thread([this] { serve(); }).detach();
        } catch (const std::system_error& error) {
            // Fewer helpers, or none: the caller runs whatever nobody else takes.
            std::fprintf(stderr, "[shared-workers] not all %u threads started: %s\n", count,
                         error.what());
        }
    }

    // Whoever wakes up does the same, so no thread has to wake all of them.
    void wake_two() {
        wanted.notify_one();
        wanted.notify_one();
    }

    void serve() {
        std::unique_lock lock(mutex);
        for (;;) {
            wanted.wait(lock, [this] { return !jobs.empty(); });
            Job* const job = jobs.front();
            if (job->drained()) {
                jobs.pop_front();
                continue;
            }
            ++job->helpers;
            lock.unlock();
            wake_two();
            job->drain();
            lock.lock();
            if (--job->helpers == 0) left.notify_all();
        }
    }

    void run(Job& job) {
        {
            const std::lock_guard lock(mutex);
            jobs.push_back(&job);
        }
        wake_two();
        job.drain();
        std::unique_lock lock(mutex);
        std::erase(jobs, &job);
        left.wait(lock, [&] { return job.helpers == 0; });
    }
};

}   // namespace

void run_shared_tasks(unsigned tasks, void (*task)(void*, unsigned), void* ctx) {
    if (tasks <= 1) {
        if (tasks) task(ctx, 0);
        return;
    }
    // Never destroyed: a detached helper may still be waiting on it while the process exits.
    static Immortal<Workers> workers;
    Job job{task, ctx, tasks};
    workers->run(job);
}

}   // namespace prosper::host
