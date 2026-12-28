// The pool that prepares draws in parallel: each draw once, no helper after the return, and no wait for
// a helper that woke up when nothing was left to do.
#include "gpu/execute/draw_realization_pool.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using prosper::gpu::DrawRealizationBatch;
using prosper::gpu::DrawRealizationPool;

struct Work {
    explicit Work(size_t draws, size_t slots) : done(draws), slot_used(slots) {}
    std::vector<std::atomic<int>> done;
    std::vector<std::atomic<int>> slot_used;
    std::atomic<bool> returned{false};
    std::atomic<int> after_return{0};
    std::unique_lock<std::mutex>* held = nullptr;   // released by the draw `release_at`
    size_t release_at = 0;
    bool throw_there = false;
};

std::shared_ptr<DrawRealizationBatch> batch_for(Work& work) {
    auto batch = std::make_shared<DrawRealizationBatch>();
    batch->context = &work;
    batch->count = work.done.size();
    batch->begin = [](void* opaque, size_t slot) {
        ++static_cast<Work*>(opaque)->slot_used.at(slot);
    };
    batch->draw = [](void* opaque, size_t draw, size_t) {
        auto& mine = *static_cast<Work*>(opaque);
        if (mine.returned) ++mine.after_return;
        ++mine.done[draw];
        if (mine.held && draw == mine.release_at) {
            mine.held->unlock();
            if (mine.throw_there) throw std::runtime_error("draw");
        }
    };
    return batch;
}

TEST(DrawRealizationPool, RunsEveryDrawOnceWithOneSlotPerHelper) {
    DrawRealizationPool pool(4);
    for (int round = 0; round < 300; ++round) {
        Work work(1 + round % 70, 4);
        const auto batch = batch_for(work);
        pool.run(batch, 3);
        for (const auto& times : work.done) ASSERT_EQ(times, 1);
        for (const auto& times : work.slot_used) ASSERT_LE(times, 1);
        ASSERT_EQ(work.slot_used[0], 1);
        ASSERT_LE(batch->joined, 3u);
        ASSERT_EQ(batch->inside, 0u);
    }
}

TEST(DrawRealizationPool, HelpersTakePart) {
    struct Meeting {
        std::atomic<bool> helper_came{false};
    } meeting;
    DrawRealizationPool pool(2);
    auto batch = std::make_shared<DrawRealizationBatch>();
    batch->context = &meeting;
    batch->count = 40;
    batch->draw = [](void* opaque, size_t, size_t slot) {
        auto& came = static_cast<Meeting*>(opaque)->helper_came;
        if (slot) came = true;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!came && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    };
    pool.run(batch, 2);
    EXPECT_TRUE(meeting.helper_came);
    EXPECT_GE(batch->joined, 1u);
}

// Helpers cannot join before the caller has reached the last draw, as if the system woke them late.
TEST(DrawRealizationPool, DoesNotWaitForAHelperThatFindsNothingLeft) {
    DrawRealizationPool pool(4);
    Work work(9, 5);
    const auto batch = batch_for(work);
    std::unique_lock held(batch->workers_mutex);
    work.held = &held;
    work.release_at = 8;
    pool.run(batch, 4);
    EXPECT_EQ(batch->joined, 0u);
    for (const auto& times : work.done) EXPECT_EQ(times, 1);
    for (size_t slot = 1; slot < work.slot_used.size(); ++slot) EXPECT_EQ(work.slot_used[slot], 0);
}

// The caller leaves with draws still to hand out: no helper may start on them once it has returned.
TEST(DrawRealizationPool, NoHelperStartsAfterTheCallerThrew) {
    DrawRealizationPool pool(4);
    std::vector<std::unique_ptr<Work>>
        all;   // outlive their batch, so a late draw is seen, not a crash
    for (int round = 0; round < 2000; ++round) {
        Work& work = *all.emplace_back(std::make_unique<Work>(60, 5));
        const auto batch = batch_for(work);
        std::unique_lock held(batch->workers_mutex);
        work.held = &held;
        work.throw_there = true;
        EXPECT_THROW(pool.run(batch, 4), std::runtime_error);
        work.returned = true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_TRUE(std::all_of(all.begin(), all.end(),
                            [](const auto& work) { return work->after_return == 0; }));
}

TEST(DrawRealizationPool, WorksWithoutHelpers) {
    DrawRealizationPool pool(0);
    Work work(10, 1);
    pool.run(batch_for(work), 5);
    for (const auto& times : work.done) EXPECT_EQ(times, 1);
}

}   // namespace
