#pragma once
// A guest mutex whose long waiters get their turn.
//
// A host mutex hands nothing over: unlock wakes a waiter, and a thread that locks again at once is
// back in before the waiter runs. A guest thread that holds a lock nearly all the time -- Wwise
// pushes audio, which sleeps, under the sound engine's lock -- then keeps everybody else out for
// good. On the console the woken thread runs at once and gets the lock. GRIS's opening movie hung here
// (#2981, #3090).
//
// So a waiter that has waited long is registered, and a thread that comes for the same mutex later
// stands back until that waiter has had it.
#include <pthread.h>

namespace prosper {

// Locks `mutex`, with the pthread result. `held_by_caller` is asked only when someone has waited
// long: a recursive lock never stands back, because the waiter cannot get in before the caller has
// let go.
int lock_guest_mutex_fairly(pthread_mutex_t* mutex, bool (*held_by_caller)(pthread_mutex_t*));

}   // namespace prosper
