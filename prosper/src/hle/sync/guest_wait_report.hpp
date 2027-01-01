// PROSPER_GUEST_WAITS=1: at the end of the run, which guest threads slept longest in the kernel's
// condition waits (semaphores, event flags, condition variables), at which guest code, and which
// thread and code woke them. Answers "what is the render thread waiting for" when prosper itself is
// idle.
#pragma once

#include <pthread.h>

#include <chrono>
#include <cstdint>

namespace prosper {

bool guest_wait_report_on();
// By the thread that is about to wake `cond`'s sleepers.
void note_guest_wake(const pthread_cond_t* cond, uint64_t rbp);

// Around one sleep. Costs a flag test while the report is off.
class GuestWaitNote {
public:
    GuestWaitNote(const pthread_cond_t* cond, uint64_t rbp);
    ~GuestWaitNote();
    GuestWaitNote(const GuestWaitNote&) = delete;
    GuestWaitNote& operator=(const GuestWaitNote&) = delete;

private:
    const pthread_cond_t* cond_ = nullptr;
    uint64_t rbp_ = 0;
    std::chrono::steady_clock::time_point start_;
};

}   // namespace prosper
