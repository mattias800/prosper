// Timed waits on a guest condition variable, on the clock its attribute selected.
//
// A guest deadline is absolute, and the guest built it from prosper's guest clocks
// (hle_kernel_time.hpp). It must be measured on those same clocks: against the host's, a short
// deadline can already be past, and a guest that retries on ETIMEDOUT spins (#5611).
#pragma once

#include "hle/sync/sync_futex.hpp"

#include <cstdint>
#include <ctime>
#include <pthread.h>

namespace prosper {

constexpr int32_t kSonyClockRealtime = 0;
constexpr int32_t kSonyClockVirtual = 1;
constexpr int32_t kSonyClockProf = 2;
constexpr int32_t kSonyClockMonotonic = 4;

inline bool valid_cond_clock(int32_t clock_id) {
    return clock_id == kSonyClockRealtime || clock_id == kSonyClockVirtual ||
           clock_id == kSonyClockProf || clock_id == kSonyClockMonotonic;
}
// The guest clocks that advance with the host's steady clock. The other two count process CPU time.
inline bool steady_cond_clock(int32_t clock_id) {
    return clock_id == kSonyClockRealtime || clock_id == kSonyClockMonotonic;
}

// The guest's current reading of `clock_id`. Returns 0 or a HOST errno.
int guest_cond_clock_now(int32_t clock_id, timespec& result);

// Time left until an absolute guest deadline; `clock_id` must be a steady_cond_clock.
uint64_t guest_deadline_remaining_ns(int32_t clock_id, const timespec& deadline);

// Waits until signalled (0) or until `deadline` on `clock_id` (ETIMEDOUT). Returns HOST errnos.
int interruptible_cond_clock_timedwait(pthread_cond_t* cond, pthread_mutex_t* mutex,
                                       const timespec& deadline, int32_t clock_id,
                                       CondWaitMutexState* mutex_state,
                                       const CondWaitMutexBookkeeping* bookkeeping);

}   // namespace prosper
