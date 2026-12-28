#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

// The operating-system half of host/memory/deferred_guest_result: closing pages, writing behind
// them, and a lock that a fault handler may take. Everything here may run inside a signal handler:
// no allocation, no stdio, errno unchanged.
namespace prosper::host {

// Guest pages can be closed to every access, with a second way to their memory. Not done yet on
// Windows (its faults are safe with off_stack_faults.hpp, the second way is missing: #5713) and not
// tried on macOS.
#if defined(__linux__)
inline constexpr bool kCanHidePages = true;
#else
inline constexpr bool kCanHidePages = false;
#endif
// Can protect_pages open pages that are reserved and have no memory? Windows opens only committed
// ones, and a page that is made read-only there would never become writable at a guest's first store.
#if defined(_WIN32)
inline constexpr bool kCanReadReservedPages = false;
#else
inline constexpr bool kCanReadReservedPages = true;
#endif
// Page access in mmap's PROT_ bits, which are the same on every POSIX host. Windows translates.
inline constexpr int kPageRead = 1, kPageWrite = 2, kPageExecute = 4;
// Whole pages; the range may span several mappings. False: some of it may have changed.
bool protect_pages(uint64_t addr, uint64_t bytes, int protection);
// The same with a memory protection key: access per thread. False where the host has none.
bool protect_pages_with_key(uint64_t addr, uint64_t bytes, int protection, int key);
// The shared file behind direct memory, past every guest mapping.
bool write_backing(int fd, uint64_t offset, const void* source, uint64_t bytes);
bool backing_equals(int fd, uint64_t offset, const void* expected, uint64_t bytes);
uint64_t signal_safe_now_ns();
void signal_safe_message(const char* text);

// A lock that a SIGSEGV handler may wait for. That is safe because its holder never allocates, never
// touches guest memory, takes no other lock, and cannot be interrupted by a signal handler (all but
// fault signals are held back meanwhile). Waiting longer than two seconds is announced on stderr.
class SignalSafeLock {
public:
    // False after `patience_ns`, or when this thread already holds it: then nothing is held.
    bool lock(uint64_t patience_ns = UINT64_MAX);
    void unlock();

private:
    std::atomic<uint32_t> word_{0};   // 0 free, 1 held, 2 held with waiters
    std::atomic<const void*> holder_{nullptr};
    uint64_t held_back_ = 0;   // the holder's signal mask, to put back
};

}   // namespace prosper::host
