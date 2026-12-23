#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

// The operating-system half of host/memory/deferred_guest_result: closing pages, writing behind
// them, and a lock that a fault handler may take. Everything here may run inside a signal handler:
// no allocation, no stdio, errno unchanged.
namespace prosper::host {

// Closing guest pages is possible at all here. False on Windows, where a page fault is reported on
// the guest's own stack and overwrites the 128 bytes below the stack pointer that guest code may
// use, and on macOS, where it has not been tried.
#if defined(__linux__)
inline constexpr bool kCanHidePages = true;
#else
inline constexpr bool kCanHidePages = false;
#endif
// `protection` in mmap's PROT_ bits.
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
