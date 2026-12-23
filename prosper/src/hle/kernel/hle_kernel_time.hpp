#pragma once

#include "host/platform/precise_sleep.hpp"

#include <cstdint>

namespace prosper {

// What the guest reads from clock_gettime(CLOCK_REALTIME) / gettimeofday() and from
// clock_gettime(CLOCK_MONOTONIC). An ABSOLUTE guest deadline was built from one of these, so it must
// be compared with the same one. The host's own clocks are not substitutes: guest realtime is
// anchored once and then follows the steady clock, so it parts from a host realtime clock that is
// disciplined at another rate or stepped, and guest monotonic counts from process start while the
// host's counts from boot. Compared with the host clocks, a short deadline is already past, and a
// guest that retries on ETIMEDOUT spins.
host::WaitDeadline guest_realtime_now();
host::WaitDeadline guest_monotonic_now();
// Moves guest realtime `us` away from where the host's clock put it; 0 undoes it.
void shift_guest_realtime_for_test(int64_t us);

// Internal GPU dependency-watchdog clock, never a guest-visible timestamp. A synchronous host
// submit holds the queue mutex and prevents its producer from advancing. Exclude excess backend
// time only from that watchdog, retaining budget_ns for completed display flips. Guest clocks and
// EOP timestamps continue on one real steady timeline, including during these scopes (#3422).
uint64_t host_gpu_progress_ns();
// A zero token means the scope was not installed (disabled or another scope is active).
uint64_t guest_clock_host_gpu_begin(uint64_t budget_ns);
void guest_clock_host_gpu_end(uint64_t token);

class HostGpuClockScope {
public:
    explicit HostGpuClockScope(uint64_t budget_ns)
        : token_(guest_clock_host_gpu_begin(budget_ns)) {}
    ~HostGpuClockScope() { guest_clock_host_gpu_end(token_); }

    HostGpuClockScope(const HostGpuClockScope&) = delete;
    HostGpuClockScope& operator=(const HostGpuClockScope&) = delete;

private:
    uint64_t token_ = 0;
};

} // namespace prosper
