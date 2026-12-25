// The helper threads that large copies and conversions are split over: each part runs exactly once and
// has finished when the call returns, also when several threads call and when a part calls again.
#include "host/platform/shared_workers.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace {

using prosper::host::run_shared_ranges;
using prosper::host::run_shared_tasks;

TEST(SharedWorkers, EveryRangeIsCoveredOnceWhateverTheSplit) {
    for (const size_t count : {size_t{0}, size_t{1}, size_t{7}, size_t{16}, size_t{1000}}) {
        for (const unsigned parts : {0u, 1u, 3u, 16u, 40u}) {
            std::vector<std::atomic<int>> seen(count);
            run_shared_ranges(count, parts, [&](size_t begin, size_t end) {
                EXPECT_LT(begin, end);
                for (size_t i = begin; i < end; ++i) ++seen[i];
            });
            for (const auto& times : seen) EXPECT_EQ(times.load(), 1) << count << "/" << parts;
        }
    }
}

TEST(SharedWorkers, OverlappingCallersEachGetTheirOwnWorkDone) {
    std::vector<std::thread> callers;
    callers.reserve(6);
    std::atomic<int> wrong{0};
    for (int caller = 0; caller < 6; ++caller) {
        callers.emplace_back([&] {
            for (int round = 0; round < 2000; ++round) {
                std::atomic<unsigned> sum{0};
                run_shared_tasks(9, [&](unsigned index) { sum += index + 1; });
                if (sum != 45) ++wrong;
            }
        });
    }
    for (auto& caller : callers) caller.join();
    EXPECT_EQ(wrong.load(), 0);
}

TEST(SharedWorkers, ATaskMayItselfSplitWork) {
    std::atomic<int> inner{0};
    run_shared_tasks(40, [&](unsigned) { run_shared_tasks(5, [&](unsigned) { ++inner; }); });
    EXPECT_EQ(inner.load(), 200);
}

TEST(SharedWorkers, WorkLeavesTheCallingThread) {
    if (std::thread::hardware_concurrency() < 2) GTEST_SKIP() << "one core";
    std::mutex mutex;
    std::set<std::thread::id> threads;
    run_shared_tasks(8, [&](unsigned) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const std::lock_guard lock(mutex);
        threads.insert(std::this_thread::get_id());
    });
    EXPECT_GT(threads.size(), 1u);
}

}   // namespace
