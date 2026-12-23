// The lock a fault handler may wait for (host/platform/hidden_pages.hpp).
#include "host/platform/hidden_pages.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <thread>
#include <vector>

#ifdef __linux__
#include <csignal>
#endif

namespace {

using prosper::host::SignalSafeLock;

TEST(SignalSafeLock, LetsOneThreadInAtATime) {
    SignalSafeLock lock;
    uint64_t count = 0;
    std::vector<std::thread> threads;
    threads.reserve(4);
    for (int t = 0; t < 4; ++t)
        threads.emplace_back([&] {
            for (int i = 0; i < 20000; ++i) {
                ASSERT_TRUE(lock.lock());
                ++count;
                lock.unlock();
            }
        });
    for (std::thread& thread : threads) thread.join();
    EXPECT_EQ(count, 80000u);
}

#ifdef __linux__
TEST(SignalSafeLock, GivesUpWhenItsPatienceEnds) {
    SignalSafeLock lock;
    ASSERT_TRUE(lock.lock());
    EXPECT_FALSE(lock.lock()) << "a second attempt by the holder must not wait for itself";
    bool taken = true;
    std::thread([&] { taken = lock.lock(1'000'000); }).join();
    EXPECT_FALSE(taken);
    lock.unlock();
    std::thread([&] {
        taken = lock.lock(1'000'000);
        if (taken) lock.unlock();
    }).join();
    EXPECT_TRUE(taken);
}

std::atomic<int> g_signals{0};

TEST(SignalSafeLock, AHandlerCannotRunOnTheHolder) {
    struct sigaction action{}, previous{};
    action.sa_handler = [](int) { ++g_signals; };
    ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
    SignalSafeLock lock;
    ASSERT_TRUE(lock.lock());
    raise(SIGUSR1);
    EXPECT_EQ(g_signals.load(), 0);
    lock.unlock();
    EXPECT_EQ(g_signals.load(), 1) << "it is late, not lost";
    sigaction(SIGUSR1, &previous, nullptr);
}
#endif

}  // namespace
