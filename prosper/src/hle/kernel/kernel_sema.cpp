#include "hle/kernel/kernel_sema.hpp"

#include "hle/sync/sync_futex.hpp"

#include <algorithm>
#include <cerrno>
#include <deque>
#include <mutex>
#include <unordered_set>

namespace prosper {
namespace {
// Without this a call after sceKernelDeleteSema used freed memory (measured: deadlock). A later create
// can reuse the address.
std::mutex g_registry_mutex;
std::unordered_set<const Sema*> g_registry;
std::atomic<uint64_t> g_deletions{1};

// A thread that gives the last unit may still look for sleepers when the thread that took it has
// deleted the semaphore already, which is how a guest ends a one-shot wait. So no object is ever
// freed, and a new semaphore gets one only after this many others were deleted: what such a thread
// then does to it is an extra wake-up.
constexpr size_t kRestingFirst = 256;
std::deque<Sema*>& resting() {
    static auto* const all = new std::deque<Sema*>;   // used until the process ends
    return *all;
}

// False once the last user left: the object rests, and a second leave would let two semaphores have it.
bool join(Sema& s) {
    int users = s.users.load();
    while (users > 0)
        if (s.users.compare_exchange_weak(users, users + 1)) return true;
    return false;
}

void leave(Sema& s) {
    if (s.users.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    interruptible_cond_forget(&s.c);
    const std::lock_guard<std::mutex> lock(g_registry_mutex);
    resting().push_back(&s);
}

void pause_cpu() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}
}   // namespace

Sema* sema_make(int64_t count, int64_t max) {
    const std::lock_guard<std::mutex> lock(g_registry_mutex);
    Sema* s = nullptr;
    if (resting().size() > kRestingFirst) {
        s = resting().front();
        resting().pop_front();
        s->deleted = false;
    } else {
        s = new Sema;
    }
    s->max = max;
    s->count = count;
    s->users = 1;
    g_registry.insert(s);
    return s;
}

// Job systems wait and signal hundreds of thousands of times per second from every worker, so a handle
// this thread has already checked is not looked up again until some semaphore is deleted.
Sema* sema_find(uint64_t handle) {
    struct Checked {
        uint64_t handle, deletions;
    };
    static thread_local Checked checked[8];
    Checked& entry = checked[(handle >> 6) & 7u];
    auto* s = reinterpret_cast<Sema*>(static_cast<uintptr_t>(handle));
    const uint64_t deletions = g_deletions.load(std::memory_order_acquire);
    if (handle && entry.handle == handle && entry.deletions == deletions) return s;
    const std::lock_guard<std::mutex> lock(g_registry_mutex);
    if (!g_registry.contains(s)) return nullptr;
    entry = {handle, deletions};
    return s;
}

bool sema_delete(uint64_t handle) {
    auto* s = reinterpret_cast<Sema*>(static_cast<uintptr_t>(handle));
    {
        const std::lock_guard<std::mutex> lock(g_registry_mutex);
        g_deletions.fetch_add(1, std::memory_order_release);
        if (!g_registry.erase(s)) return false;
    }
    interruptible_mutex_lock(&s->m);
    s->deleted = true;
    interruptible_cond_broadcast(&s->c);
    pthread_mutex_unlock(&s->m);
    leave(*s);
    return true;
}

bool sema_try_take(Sema& s, int64_t need) {
    int64_t count = s.count.load();
    while (count >= need)
        if (s.count.compare_exchange_weak(count, count - need)) return true;
    return false;
}

SemaWait sema_wait(Sema& s, int64_t need, const timespec* deadline) {
    if (sema_try_take(s, need)) return SemaWait::Taken;
    if (!join(s)) return SemaWait::Deleted;
    bool taken = false;
    // Some microseconds, which is less than going to sleep and being woken costs.
    for (int spin = 0; spin < 100 && !taken && !s.deleted; ++spin) {
        pause_cpu();
        taken = s.count.load(std::memory_order_relaxed) >= need && sema_try_take(s, need);
    }
    if (!taken) {
        interruptible_mutex_lock(&s.m);
        // Announced before the count is looked at, and sema_give does it the other way round: either
        // this thread sees the new units or that one sees a sleeper.
        s.asleep.fetch_add(1);
        s.asleep_wide += need > 1;
        int result = 0;
        while (!s.deleted && !(taken = sema_try_take(s, need)) && result != ETIMEDOUT)
            result = deadline ? interruptible_cond_timedwait(&s.c, &s.m, deadline,
                                                             GuestWaitKind::Semaphore,
                                                             reinterpret_cast<uintptr_t>(&s))
                              : interruptible_cond_wait(&s.c, &s.m, GuestWaitKind::Semaphore,
                                                        reinterpret_cast<uintptr_t>(&s));
        s.asleep_wide -= need > 1;
        s.asleep.fetch_sub(1);
        pthread_mutex_unlock(&s.m);
    }
    const bool deleted = s.deleted;
    leave(s);
    return taken ? SemaWait::Taken : deleted ? SemaWait::Deleted : SemaWait::TimedOut;
}

bool sema_give(Sema& s, int64_t units) {
    int64_t count = s.count.load();
    do {
        if (count + units > s.max) return false;
    } while (!s.count.compare_exchange_weak(count, count + units));
    if (!s.asleep.load()) return true;
    interruptible_mutex_lock(&s.m);
    const int asleep = s.asleep.load();
    // One unit serves one waiter, so wake only as many as there are new units: waking everybody made a
    // job system's idle workers fight for one unit at every signal. A waiter that needs several units
    // may have to be passed over, so with one of those asleep everybody checks.
    if (s.asleep_wide > 0 || (asleep > 1 && asleep <= units)) {
        interruptible_cond_broadcast(&s.c);
    } else {
        for (int64_t i = std::min<int64_t>(units, asleep); i > 0; --i)
            interruptible_cond_signal(&s.c);
    }
    pthread_mutex_unlock(&s.m);
    return true;
}

}   // namespace prosper
