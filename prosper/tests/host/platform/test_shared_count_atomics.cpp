// std::shared_ptr counts stay exact while weak_ptr::lock() runs on other threads. The MinGW toolchain's
// own library functions lose updates there and free live objects (shared_count_atomics.cpp).
#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

namespace {

TEST(SharedCountAtomics, CopiesAndWeakLocksOnManyThreadsKeepTheCount) {
    constexpr int kThreads = 4, kRounds = 300000;
    // The spare owners keep the object alive where updates are lost, so that the test fails instead of
    // crashing.
    std::vector<std::shared_ptr<int>> owners(kThreads * kRounds, std::make_shared<int>(7));
    const std::weak_ptr<int> weak = owners.front();
    std::atomic<int> ready{0}, missing{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int i = 0; i < kThreads; ++i)
        threads.emplace_back([&] {
            const std::shared_ptr<int> own = owners.front();
            for (++ready; ready.load() < kThreads;) {}
            for (int round = 0; round < kRounds; ++round) {
                const auto locked = weak.lock();
                const std::shared_ptr<int> copied = own;
                if (!locked || *copied != 7) ++missing;
            }
        });
    for (auto& thread : threads) thread.join();
    EXPECT_EQ(missing.load(), 0);
    EXPECT_EQ(owners.front().use_count(), kThreads * kRounds);
}

}   // namespace
