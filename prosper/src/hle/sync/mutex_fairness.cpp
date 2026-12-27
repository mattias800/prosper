#include "hle/sync/mutex_fairness.hpp"

#include "hle/sync/sync_futex.hpp"

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <thread>

namespace prosper {
namespace {
using namespace std::chrono_literals;
constexpr auto kLongWait = 2ms;    // ordinary contention is over by then
constexpr auto kMostYield = 20ms;  // the holder may need the very thread that stands back
constexpr auto kLook = 100us;

// The mutexes with long waiters, by address. Of two that want one slot at a time, the second goes
// without. Changed under g_registration, which only a thread that has waited long takes.
struct Entry {
    std::atomic<const pthread_mutex_t*> mutex{nullptr};
    std::atomic<uint32_t> waiters{0};
};
constinit std::array<Entry, 1024> g_entries;
std::mutex g_registration;

Entry& entry_for(const pthread_mutex_t* mutex) {
    const uint64_t key = reinterpret_cast<uintptr_t>(mutex) >> 4;
    return g_entries[(key ^ (key >> 10)) % g_entries.size()];
}

class LongWaiter {
public:
    explicit LongWaiter(const pthread_mutex_t* mutex) : entry_(entry_for(mutex)) {
        const std::scoped_lock lock(g_registration);
        in_ = !entry_.waiters.load() || entry_.mutex.load() == mutex;
        if (!in_) return;
        entry_.mutex.store(mutex);
        entry_.waiters.fetch_add(1);
    }
    ~LongWaiter() {
        if (!in_) return;
        const std::scoped_lock lock(g_registration);
        entry_.waiters.fetch_sub(1);
    }
    LongWaiter(const LongWaiter&) = delete;
    LongWaiter& operator=(const LongWaiter&) = delete;

private:
    Entry& entry_;
    bool in_ = false;
};

// One relaxed load; asked before every lock.
bool has_long_waiter(const pthread_mutex_t* mutex) {
    const Entry& entry = entry_for(mutex);
    return entry.waiters.load(std::memory_order_relaxed) != 0 &&
           entry.mutex.load(std::memory_order_relaxed) == mutex;
}
}   // namespace

int lock_guest_mutex_fairly(pthread_mutex_t* mutex, bool (*held_by_caller)(pthread_mutex_t*)) {
    if (has_long_waiter(mutex) && !held_by_caller(mutex)) {
        const auto until = std::chrono::steady_clock::now() + kMostYield;
        do std::this_thread::sleep_for(kLook);
        while (has_long_waiter(mutex) && std::chrono::steady_clock::now() < until);
    }
    int result = pthread_mutex_trylock(mutex);
    if (result != EBUSY) return result;
    result = interruptible_mutex_lock_for(mutex, kLongWait / std::chrono::nanoseconds(1));
    if (result != ETIMEDOUT) return result;
    const LongWaiter waiting(mutex);
    return interruptible_mutex_lock(mutex);
}

}   // namespace prosper
