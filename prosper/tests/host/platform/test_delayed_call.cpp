#include "host/platform/delayed_call.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using prosper::host::call_after;

namespace {
// Collects what ran, on the test's side of the thread.
struct Ran {
    std::mutex mutex;
    std::condition_variable grew;
    std::vector<int> order;
    std::set<std::thread::id> threads;

    void add(int value) {
        const std::lock_guard lock(mutex);
        order.push_back(value);
        threads.insert(std::this_thread::get_id());
        grew.notify_all();
    }
    bool wait_for(size_t count) {
        std::unique_lock lock(mutex);
        return grew.wait_for(lock, 20s, [&] { return order.size() >= count; });
    }
};
}   // namespace

TEST(DelayedCall, RunsInTheOrderTheyFallDueOnOneThread) {
    Ran ran;
    call_after(300ms, [&] { ran.add(3); });
    call_after(100ms, [&] { ran.add(1); });
    call_after(200ms, [&] { ran.add(2); });
    ASSERT_TRUE(ran.wait_for(3));
    EXPECT_EQ(ran.order, (std::vector{1, 2, 3}));
    EXPECT_EQ(ran.threads.size(), 1u);
}

TEST(DelayedCall, NeverRunsEarly) {
    Ran ran;
    size_t asked_for = 0;
    for (const auto delay : {0us, 1us, 900us, 2000us, 15000us}) {
        const auto asked = std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point at;
        call_after(delay, [&] {
            at = std::chrono::steady_clock::now();
            ran.add(0);
        });
        ASSERT_TRUE(ran.wait_for(++asked_for));   // it may have run already
        EXPECT_GE(at - asked, delay);
    }
}

#if defined(_WIN32)
// The ordinary sleeps and waits of this toolchain take 15.6 ms at least.
TEST(DelayedCall, TwoMillisecondsAreNotFifteenOnWindows) {
    Ran ran;
    const auto start = std::chrono::steady_clock::now();
    for (size_t i = 1; i <= 40; ++i) {
        call_after(2ms, [&] { ran.add(0); });
        ASSERT_TRUE(ran.wait_for(i));
    }
    EXPECT_LT(std::chrono::steady_clock::now() - start, 40 * 10ms);
}
#endif

TEST(DelayedCall, ACallMayAskForTheNext) {
    Ran ran;
    std::function<void()> again = [&] {
        if (ran.order.size() < 4) call_after(1ms, again);
        ran.add(0);
    };
    call_after(1ms, again);
    EXPECT_TRUE(ran.wait_for(5));
}

TEST(DelayedCall, AnEndlessDelayHoldsNothingUp) {
    Ran ran;
    call_after(std::chrono::nanoseconds::max(), [] {});
    call_after(1ms, [&] { ran.add(1); });
    EXPECT_TRUE(ran.wait_for(1));
}

TEST(DelayedCall, NoneIsLostWhenManyThreadsAsk) {
    Ran ran;
    std::vector<std::thread> askers;
    askers.reserve(8);
    for (int t = 0; t < 8; ++t)
        askers.emplace_back([&, t] {
            for (int i = 0; i < 500; ++i)
                call_after(std::chrono::microseconds((i * 37 + t) % 3000),
                           [&ran, i] { ran.add(i); });
        });
    for (auto& asker : askers) asker.join();
    EXPECT_TRUE(ran.wait_for(4000));
}
