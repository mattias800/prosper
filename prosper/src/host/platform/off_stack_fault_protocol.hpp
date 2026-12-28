#pragma once

#include <atomic>
#include <cstdint>

// What this process and its fault helper (tools/fault_helper) share: one page range of shared
// memory, and the record the helper leaves on a handler stack. Both are built from one tree and
// `size` catches a helper from another one.
namespace prosper::host::off_stack_fault {

inline constexpr uint32_t kSlots = 1024;   // threads that have faulted and still live
inline constexpr uint64_t kStackBytes = 0x10000;
enum : uint32_t { kStarting, kRunning, kFailed };

struct Shared {
    uint32_t size = sizeof(Shared);
    uint32_t error = 0;   // GetLastError() of a helper that failed
    std::atomic<uint32_t> state{kStarting};
    uint64_t thunk = 0;
    uint64_t stacks = 0;   // kSlots * kStackBytes of reserved memory; the helper commits
    std::atomic<uint64_t> begin{UINT64_MAX}, end{0};   // the covered range
    std::atomic<uint64_t> delivered{0};
    std::atomic<uint64_t> other{0};   // faults and other exceptions that were not ours
    // The handler declined: hand the slot's next fault to the ordinary handlers.
    std::atomic<uint32_t> declined[kSlots] = {};
};

// At the top of a handler stack. The first five words are what IRETQ pops.
struct alignas(64) Record {
    uint64_t rip, cs, flags, rsp, ss;
    uint64_t address, write, slot;
};
static_assert(sizeof(Record) == 64);

}   // namespace prosper::host::off_stack_fault
