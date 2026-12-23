// Timed condition waits measured on the guest's own clocks. See cond_clock.hpp.
#include "hle/sync/cond_clock.hpp"

#include "hle/kernel/hle_kernel_time.hpp"   // the clocks a guest deadline is written in
#include "hle/sync/pthread_slot.hpp"
#include "host/platform/process_cpu_time.hpp"

#include <cerrno>
#include <chrono>

namespace prosper {
namespace {
constexpr int64_t kCondClockSliceNs = 50'000'000;

bool timespec_reached(const timespec& now, const timespec& deadline) {
    return now.tv_sec > deadline.tv_sec ||
           (now.tv_sec == deadline.tv_sec && now.tv_nsec >= deadline.tv_nsec);
}

timespec stable_slice_duration(const timespec& selected_now, const timespec& selected_deadline) {
    int64_t wait_ns = kCondClockSliceNs;
    if (selected_deadline.tv_sec == selected_now.tv_sec) {
        wait_ns = selected_deadline.tv_nsec - selected_now.tv_nsec;
    } else if (selected_deadline.tv_sec == selected_now.tv_sec + 1) {
        const int64_t remainder =
            1'000'000'000ll - selected_now.tv_nsec + selected_deadline.tv_nsec;
        if (remainder < wait_ns) wait_ns = remainder;
    }
    return timespec{(time_t)(wait_ns / 1'000'000'000ll), (long)(wait_ns % 1'000'000'000ll)};
}

uint64_t steady_now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

// Sony's Virtual clock is process user CPU time; Prof adds kernel CPU time. Neither is a
// portable pthread condattr clock, so collect them explicitly on every bounded wait slice.
int guest_cond_clock_now(int32_t clock_id, timespec& result) {
    if (steady_cond_clock(clock_id)) {
        const host::WaitDeadline now =
            clock_id == kSonyClockRealtime ? guest_realtime_now() : guest_monotonic_now();
        result = timespec{(time_t)now.sec, (long)now.nsec};
        return 0;
    }
    // A HOST errno on purpose: it flows up to the handlers, which translate exactly once.
    host::ProcessCpuTime used;
    if (const int rc = host::read_process_cpu_time(used)) return rc;
    const uint64_t ns = used.user_ns + (clock_id == kSonyClockProf ? used.kernel_ns : 0);
    result = timespec{(time_t)(ns / 1'000'000'000ull), (long)(ns % 1'000'000'000ull)};
    return 0;
}

// How long a guest deadline on the realtime or the monotonic clock still has to run.
uint64_t guest_deadline_remaining_ns(int32_t clock_id, const timespec& deadline) {
    timespec now{};
    (void)guest_cond_clock_now(clock_id, now);   // cannot fail for these two clocks
    return host::ns_until_deadline({(int64_t)now.tv_sec, (int64_t)now.tv_nsec},
                                   {(int64_t)deadline.tv_sec, (int64_t)deadline.tv_nsec});
}

namespace {
// Realtime and monotonic guest deadlines. Both guest clocks advance with the host's steady clock,
// so the deadline is converted to an interval ONCE and that interval is spent on it: no wall-clock
// step can shorten or stretch the wait, and there is nothing to poll. Under PROSPER_DET_CLOCK the
// monotonic clock counts flips instead; the interval is then only as exact as the flip rate.
int cond_wait_steady_interval(pthread_cond_t* cond, pthread_mutex_t* mutex, uint64_t remaining_ns,
                              CondWaitMutexState* mutex_state,
                              const CondWaitMutexBookkeeping* bookkeeping) {
    const uint64_t initial_generation = guest_cond_generation(cond);
    const uint64_t end_ns = steady_now_ns() + remaining_ns;   // capped by ns_until_deadline
    // The wait happens even for a deadline already past: POSIX releases and re-acquires the
    // mutex either way, and a guest polling with such a deadline relies on that to let the
    // signalling thread in.
    for (;;) {
        const timespec interval{(time_t)(remaining_ns / 1'000'000'000ull),
                                (long)(remaining_ns % 1'000'000'000ull)};
        const int result = interruptible_cond_timedwait_relative(
            cond, mutex, &interval, GuestWaitKind::ConditionSequence, 0, mutex_state, bookkeeping);
        if (result != ETIMEDOUT) return result;
        // One host wait may give up early. The guest reads ETIMEDOUT as "it did not happen", so
        // report it only once the interval has really passed.
        const uint64_t now_ns = steady_now_ns();
        if (now_ns >= end_ns) return ETIMEDOUT;
        if (guest_cond_generation(cond) != initial_generation) return 0;
        remaining_ns = end_ns - now_ns;
    }
}

}   // namespace

int interruptible_cond_clock_timedwait(pthread_cond_t* cond, pthread_mutex_t* mutex,
                                       const timespec& deadline, int32_t clock_id,
                                       CondWaitMutexState* mutex_state,
                                       const CondWaitMutexBookkeeping* bookkeeping) {
    if (mutex_state) *mutex_state = {};
    if (!valid_cond_clock(clock_id)) return EINVAL;
    if (steady_cond_clock(clock_id))
        return cond_wait_steady_interval(
            cond, mutex, guest_deadline_remaining_ns(clock_id, deadline), mutex_state, bookkeeping);

    // Virtual and Prof count process CPU time, which no host wait can sleep on: poll in slices.
    const uint64_t initial_generation = guest_cond_generation(cond);
    for (;;) {
        timespec selected_now{};
        int result = guest_cond_clock_now(clock_id, selected_now);
        if (result != 0) return result;
        if (timespec_reached(selected_now, deadline)) return ETIMEDOUT;

        const timespec slice = stable_slice_duration(selected_now, deadline);
        result = interruptible_cond_timedwait_relative(
            cond, mutex, &slice, GuestWaitKind::ConditionSequence, 0, mutex_state, bookkeeping);
        if (result != ETIMEDOUT) return result;
        // A signal can land between two host timed waits. Treat a generation change as a
        // permitted spurious wake instead of losing the signal during clock conversion.
        if (guest_cond_generation(cond) != initial_generation) return 0;
    }
}

}   // namespace prosper
