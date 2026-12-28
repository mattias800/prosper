#include "host/platform/delayed_call.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#else
#include <condition_variable>
#endif

namespace prosper::host {
namespace {

using Clock = std::chrono::steady_clock;

// Wakes one thread at a given time, or at once. Both calls are made with the lock held; a wake for
// no reason is allowed.
#if defined(_WIN32)
// A condition variable waits in steps of 15.6 ms here (precise_sleep.cpp), so a timer does both.
class Alarm {
public:
    void wait_until(std::unique_lock<std::mutex>& lock, Clock::time_point when) {
        using Ticks = std::chrono::duration<LONGLONG, std::ratio<1, 10'000'000>>;
        set(std::max<LONGLONG>(std::chrono::ceil<Ticks>(when - Clock::now()).count(), 1));
        lock.unlock();
        WaitForSingleObject(timer_, INFINITE);
        lock.lock();
    }
    void ring() { set(1); }

private:
    void set(LONGLONG ticks) {
        LARGE_INTEGER due;
        due.QuadPart = -ticks;   // negative: from now
        SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE);
    }
    static HANDLE create() {
        if (const HANDLE precise = CreateWaitableTimerExW(
                nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS))
            return precise;
        return CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);   // before 1803
    }
    HANDLE timer_ = create();
};
#else
class Alarm {
public:
    void wait_until(std::unique_lock<std::mutex>& lock, Clock::time_point when) {
        rung_.wait_until(lock, when);
    }
    void ring() { rung_.notify_one(); }

private:
    std::condition_variable rung_;
};
#endif

constexpr std::chrono::hours kIdle{24};

struct Calls {
    std::mutex mutex;
    Alarm alarm;
    // Equal times keep the order they were asked for: a multimap inserts after its equals.
    std::multimap<Clock::time_point, std::function<void()>> due;

    Calls() {
        std::thread([this] { serve(); }).detach();
    }

    void serve() noexcept {
        std::unique_lock lock(mutex);
        for (;;) {
            const auto now = Clock::now();
            if (due.empty() || due.begin()->first > now) {
                // In days, so that no wait overflows on the way to the system.
                alarm.wait_until(lock, due.empty() ? now + kIdle
                                                   : std::min(due.begin()->first, now + kIdle));
                continue;
            }
            auto first = due.extract(due.begin());
            lock.unlock();
            first.mapped()();
            first = {};   // what it captured may lock too
            lock.lock();
        }
    }
};

}   // namespace

void call_after(std::chrono::nanoseconds delay, std::function<void()> body) {
    static Calls& calls = *new Calls;   // its thread outlives static destruction
    const auto now = Clock::now();
    // A guest may ask for more time than the clock can count.
    const auto when = delay < Clock::time_point::max() - now
                          ? now + std::chrono::ceil<Clock::duration>(delay)
                          : Clock::time_point::max();
    const std::lock_guard lock(calls.mutex);
    // Two statements: in one comparison `begin` may be taken before the insertion, and the thread
    // then sleeps through the call.
    const auto added = calls.due.emplace(when, std::move(body));
    if (added == calls.due.begin()) calls.alarm.ring();
}

}   // namespace prosper::host
