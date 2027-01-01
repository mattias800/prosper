// A semaphore signal wakes only as many waiters as it brings units. These tests hold the other side
// of that bargain: no unit may be left lying while somebody who could take it sleeps.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/kernel/sce_errno.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

using namespace prosper;
using namespace std::chrono_literals;

struct Api {
    HleFn create, wait, signal, poll, destroy;
    Api() {
        register_builtin_hle();
        create = Hle::lookup(nid_hash("sceKernelCreateSema"));
        wait = Hle::lookup(nid_hash("sceKernelWaitSema"));
        signal = Hle::lookup(nid_hash("sceKernelSignalSema"));
        poll = Hle::lookup(nid_hash("sceKernelPollSema"));
        destroy = Hle::lookup(nid_hash("sceKernelDeleteSema"));
    }
    uint64_t make(int64_t max) const {
        void* sema = nullptr;
        static const char name[] = "wakeups";
        EXPECT_EQ(create(reinterpret_cast<uintptr_t>(&sema), reinterpret_cast<uintptr_t>(name), 0,
                         0, static_cast<uint64_t>(max), 0),
                  0u);
        return reinterpret_cast<uintptr_t>(sema);
    }
};

const Api& api() {
    static const Api instance;
    return instance;
}

template <class Predicate>
bool within(std::chrono::milliseconds limit, Predicate done) {
    const auto end = std::chrono::steady_clock::now() + limit;
    while (!done()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

TEST(KernelSemaWakeups, EverySignalledUnitReachesASleeper) {
    const uint64_t sema = api().make(1000);
    std::atomic<int> served{0};
    std::vector<std::thread> waiters;
    waiters.reserve(8);
    for (int i = 0; i < 8; ++i)
        waiters.emplace_back([&] {
            if (api().wait(sema, 1, 0, 0, 0, 0) == 0) ++served;
        });
    std::this_thread::sleep_for(30ms);
    int expected = 0;
    for (const int units : {1, 2, 1, 4}) {
        EXPECT_EQ(api().signal(sema, units, 0, 0, 0, 0), 0u);
        expected += units;
        EXPECT_TRUE(within(2000ms, [&] { return served == expected; }))
            << served << '/' << expected;
    }
    for (auto& t : waiters) t.join();
    EXPECT_EQ(api().poll(sema, 1, 0, 0, 0, 0), hle::kSceKernelErrorEBUSY);
    api().destroy(sema, 0, 0, 0, 0, 0);
}

TEST(KernelSemaWakeups, AUnitIsNotSpentOnAWaiterThatNeedsMore) {
    const uint64_t sema = api().make(10);
    std::atomic<bool> wide{false}, narrow{false};
    std::thread a([&] {
        api().wait(sema, 3, 0, 0, 0, 0);
        wide = true;
    });
    std::this_thread::sleep_for(20ms);   // the wide one is first in line
    std::thread b([&] {
        api().wait(sema, 1, 0, 0, 0, 0);
        narrow = true;
    });
    std::this_thread::sleep_for(20ms);
    api().signal(sema, 1, 0, 0, 0, 0);
    EXPECT_TRUE(within(2000ms, [&] { return narrow.load(); }));
    EXPECT_FALSE(wide);
    api().signal(sema, 3, 0, 0, 0, 0);
    EXPECT_TRUE(within(2000ms, [&] { return wide.load(); }));
    a.join();
    b.join();
    api().destroy(sema, 0, 0, 0, 0, 0);
}

TEST(KernelSemaWakeups, NothingIsLostUnderLoad) {
    const uint64_t sema = api().make(1'000'000);
    constexpr int kUnits = 40000;
    std::atomic<int> taken{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    threads.reserve(6);
    for (int i = 0; i < 6; ++i)
        threads.emplace_back([&, i] {
            const uint64_t need = i == 0 ? 2 : 1;
            while (!stop) {
                uint32_t timeout = i % 2 ? 200u : 50'000u;
                if (api().wait(sema, need, reinterpret_cast<uintptr_t>(&timeout), 0, 0, 0) == 0)
                    taken += static_cast<int>(need);
            }
        });
    for (int i = 0; i < kUnits / 2; ++i) {
        api().signal(sema, 1, 0, 0, 0, 0);
        if (i % 64 == 0) std::this_thread::sleep_for(50us);
    }
    for (int i = 0; i < kUnits / 4; ++i) api().signal(sema, 2, 0, 0, 0, 0);
    EXPECT_TRUE(within(10000ms, [&] { return taken == kUnits; })) << taken;
    stop = true;
    for (auto& t : threads) t.join();
    api().destroy(sema, 0, 0, 0, 0, 0);
}

// A one-shot wait: the thread that was waiting deletes the semaphore while the signal may still be on
// its way out.
TEST(KernelSemaWakeups, TheWaiterMayDeleteWhatItWaitedFor) {
    std::atomic<uint64_t> posted{0};
    std::atomic<int> failures{0};
    constexpr int kRounds = 20000;
    std::thread signaller([&] {
        for (int i = 0; i < kRounds; ++i) {
            uint64_t sema = 0;
            while (!(sema = posted.exchange(0))) std::this_thread::yield();
            if (api().signal(sema, 1, 0, 0, 0, 0) != 0) ++failures;
        }
    });
    for (int i = 0; i < kRounds; ++i) {
        const uint64_t sema = api().make(1);
        posted = sema;
        if (api().wait(sema, 1, 0, 0, 0, 0) != 0) ++failures;
        if (api().destroy(sema, 0, 0, 0, 0, 0) != 0) ++failures;
    }
    signaller.join();
    EXPECT_EQ(failures, 0);
}

TEST(KernelSemaWakeups, SemaphoresMadeAfterRacingDeletesAreSeparate) {
    for (int round = 0; round < 400; ++round) {
        const uint64_t sema = api().make(1);
        std::vector<std::thread> waiters;
        waiters.reserve(3);
        for (int i = 0; i < 3; ++i)
            waiters.emplace_back([&] { api().wait(sema, 1, 0, 0, 0, 0); });
        api().destroy(sema, 0, 0, 0, 0, 0);
        for (auto& t : waiters) t.join();
    }
    std::vector<uint64_t> live;
    for (int i = 0; i < 800; ++i) live.push_back(api().make(1));
    std::ranges::sort(live);
    EXPECT_EQ(std::ranges::adjacent_find(live), live.end());
    for (const uint64_t sema : live) {
        EXPECT_EQ(api().poll(sema, 1, 0, 0, 0, 0), hle::kSceKernelErrorEBUSY);
        EXPECT_EQ(api().destroy(sema, 0, 0, 0, 0, 0), 0u);
    }
}

TEST(KernelSemaWakeups, ADeletedHandleIsRefusedAfterThisThreadUsedIt) {
    const uint64_t sema = api().make(4);
    EXPECT_EQ(api().signal(sema, 1, 0, 0, 0, 0), 0u);
    EXPECT_EQ(api().poll(sema, 1, 0, 0, 0, 0), 0u);
    std::thread([&] { api().destroy(sema, 0, 0, 0, 0, 0); }).join();
    EXPECT_EQ(api().signal(sema, 1, 0, 0, 0, 0), hle::kSceKernelErrorESRCH);
    EXPECT_EQ(api().wait(sema, 1, 0, 0, 0, 0), hle::kSceKernelErrorESRCH);
    EXPECT_EQ(api().poll(sema, 1, 0, 0, 0, 0), hle::kSceKernelErrorESRCH);
}

}   // namespace
