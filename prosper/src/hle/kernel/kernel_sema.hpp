// The object behind a guest semaphore handle (SceKernelSema), and which handles are still valid. The
// calls themselves are in hle_kernel.cpp.
#pragma once

#include <cstdint>

#include <pthread.h>

namespace prosper {

struct Sema {
    pthread_mutex_t m;
    pthread_cond_t c;
    int64_t count;
    int64_t max;
    // A delete under blocked waiters leaves the object to the last of them: freeing it there would take
    // the mutex and the condition out from under them.
    bool deleted;
    int waiters;
    int asleep;   // waiters inside the condition wait
    int asleep_wide;   // ... of those, the ones that need more than one unit
};

Sema* sema_make(int64_t count, int64_t max);
void sema_destroy(Sema*);
// Null for a handle that the guest may not use: a deleted one is ESRCH on the console.
Sema* sema_find(uint64_t handle);
// Remove-and-return in one step so two concurrent deletes of one handle cannot both succeed.
Sema* sema_take(uint64_t handle);

}   // namespace prosper
