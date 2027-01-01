// The object behind a guest semaphore handle (SceKernelSema), and which handles are still valid. The
// calls themselves are in hle_kernel.cpp.
#pragma once

#include <atomic>
#include <cstdint>

#include <pthread.h>

namespace prosper {

// The count is taken and given without a lock. The mutex and the condition only put a thread to sleep
// and wake it, and nobody touches them while nobody sleeps: a job system waits and signals hundreds of
// thousands of times per second, and its threads spent more time on a mutex around the count than on
// jobs (Ninja Gaiden 4).
struct Sema {
    std::atomic<int64_t> count{0};
    int64_t max = 0;
    std::atomic<bool> deleted{false};
    std::atomic<int> users{0};   // the handle, and each thread in the slow part of a wait
    std::atomic<int> asleep{0};   // threads at the condition; changed under the mutex
    int asleep_wide = 0;   // ... of those, the ones that need more than one unit
    pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t c = PTHREAD_COND_INITIALIZER;
};

Sema* sema_make(int64_t count, int64_t max);
// Null for a handle that the guest may not use: a deleted one is ESRCH on the console.
Sema* sema_find(uint64_t handle);
// False for such a handle. Threads that wait leave with SemaWait::Deleted.
bool sema_delete(uint64_t handle);

enum class SemaWait : uint8_t { Taken, TimedOut, Deleted };
// Until `need` units were there for this thread, or for ever without a deadline (CLOCK_REALTIME).
SemaWait sema_wait(Sema& s, int64_t need, const timespec* deadline);
bool sema_try_take(Sema& s, int64_t need);
// False, and nothing happens, when there would be more than `max`.
bool sema_give(Sema& s, int64_t units);

}   // namespace prosper
