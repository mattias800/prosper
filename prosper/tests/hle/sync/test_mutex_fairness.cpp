// A thread that waits for a guest mutex gets it although another one holds it nearly all the time
// (hle/sync/mutex_fairness.hpp). Through the guest's own entry points.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

uint64_t call(const char* name, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) {
    const auto fn = prosper::Hle::lookup(prosper::nid_hash(name));
    return fn ? fn(a, b, c, 0, 0, 0) : ~uint64_t{0};
}
uint64_t address(const void* p) {
    return reinterpret_cast<uintptr_t>(p);
}

class MutexFairness : public testing::Test {
protected:
    static void SetUpTestSuite() { prosper::register_builtin_hle(); }
    void make(bool recursive) {
        std::array<uint64_t, 8> attributes{};
        ASSERT_EQ(call("scePthreadMutexattrInit", address(attributes.data())), 0u);
        if (recursive) {
            ASSERT_EQ(call("scePthreadMutexattrSettype", address(attributes.data()), 2), 0u);
        }
        ASSERT_EQ(call("scePthreadMutexInit", address(&mutex_), address(attributes.data())), 0u);
    }
    uint64_t lock() { return call("scePthreadMutexLock", address(&mutex_)); }
    uint64_t unlock() { return call("scePthreadMutexUnlock", address(&mutex_)); }

    uint64_t mutex_ = 0;
};
}   // namespace

// Wwise's audio thread: sleeps under the lock and takes it back at once. The other thread wants the
// lock twenty times; a host mutex alone lets it in now and then or never.
TEST_F(MutexFairness, AWaiterGetsInBetweenTwoLocksOfABusyThread) {
    make(false);
    std::atomic<bool> stop{false}, started{false};
    std::thread busy([&] {
        while (!stop.load()) {
            EXPECT_EQ(lock(), 0u);
            started = true;
            std::this_thread::sleep_for(5ms);
            EXPECT_EQ(unlock(), 0u);
        }
    });
    while (!started.load()) std::this_thread::yield();
    int turns = 0;
    const auto until = Clock::now() + 2s;
    std::thread waiter([&] {
        for (; turns < 20 && Clock::now() < until; ++turns) {
            EXPECT_EQ(lock(), 0u);
            EXPECT_EQ(unlock(), 0u);
        }
    });
    std::this_thread::sleep_until(until);
    stop = true;
    busy.join();
    waiter.join();
    EXPECT_EQ(turns, 20);
}

// The holder of a recursive mutex locks it again while another thread waits. It must not stand back:
// the waiter cannot get in before it has finished.
TEST_F(MutexFairness, ARecursiveLockDoesNotStandBack) {
    make(true);
    ASSERT_EQ(lock(), 0u);
    std::thread waiter([&] {
        EXPECT_EQ(lock(), 0u);
        EXPECT_EQ(unlock(), 0u);
    });
    std::this_thread::sleep_for(50ms);   // long enough to be a long waiter
    const auto start = Clock::now();
    for (int i = 0; i < 100; ++i) EXPECT_EQ(lock(), 0u);
    const auto took = Clock::now() - start;
    for (int i = 0; i < 101; ++i) EXPECT_EQ(unlock(), 0u);
    waiter.join();
    EXPECT_LT(took, 500ms);   // standing back costs 20 ms each time
}
