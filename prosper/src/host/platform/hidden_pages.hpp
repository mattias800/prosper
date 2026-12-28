#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

// The operating-system half of host/memory/deferred_guest_result: closing pages, writing behind
// them, and a lock that a fault handler may take. Everything here may run inside a signal handler:
// no allocation, no stdio, errno unchanged.
namespace prosper::host {

// Guest pages can be closed to every access, with a second way to their memory. Not tried on macOS.
#if defined(__linux__) || defined(_WIN32)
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
// And right now? On Windows only while the fault helper runs (off_stack_faults.hpp).
bool can_hide_pages_now();
// Page access in mmap's PROT_ bits, which are the same on every POSIX host. Windows translates.
inline constexpr int kPageRead = 1, kPageWrite = 2, kPageExecute = 4;
// Whole pages; the range may span several mappings. False: some of it may have changed.
bool protect_pages(uint64_t addr, uint64_t bytes, int protection);
// The same with a memory protection key: access per thread. False where the host has none.
bool protect_pages_with_key(uint64_t addr, uint64_t bytes, int protection, int key);
// The memory behind direct memory, past every guest mapping. Linux: the file's descriptor. Windows:
// where offset 0 would be in a view of the whole section that only prosper knows. kNoBacking: none.
using BackingHandle = std::intptr_t;
inline constexpr BackingHandle kNoBacking = -1;
bool write_backing(BackingHandle backing, uint64_t offset, const void* source, uint64_t bytes);
bool backing_equals(BackingHandle backing, uint64_t offset, const void* expected, uint64_t bytes);
uint64_t signal_safe_now_ns();
void signal_safe_message(const char* text);
// One number per thread and use, 0 at first, that a fault handler may read and write. A thread_local
// may not be: MinGW allocates it at the thread's first use.
enum class ThreadWord : uint8_t { ResultReader, SettledFault, kCount };
uint64_t thread_word(ThreadWord which);
void set_thread_word(ThreadWord which, uint64_t value);
#if defined(_WIN32)
// The first `bytes` of a section, writable, high up where no guest mapping goes. Null on failure.
void* map_section_out_of_the_way(void* section, uint64_t bytes);
// Whether the thread may hold a SignalSafeLock or wait for one; it must not be redirected then.
bool thread_uses_signal_safe_lock(unsigned long thread_id);
#endif

// A lock that a SIGSEGV handler may wait for. That is safe because its holder never allocates, never
// touches guest memory, takes no other lock, and cannot be interrupted by a signal handler (all but
// fault signals are held back meanwhile; on Windows, where a guest's signal suspends and redirects
// the thread, suspend_outside_fault_handler passes over it). Waiting longer than two seconds is announced on stderr.
class SignalSafeLock {
public:
    // False after `patience_ns`, or when this thread already holds it: then nothing is held.
    bool lock(uint64_t patience_ns = UINT64_MAX);
    void unlock();

private:
    std::atomic<uint32_t> word_{0};   // 0 free, 1 held, 2 held with waiters
    std::atomic<const void*> holder_{nullptr};
    uint64_t held_back_ = 0;   // the holder's signal mask, to put back
    std::atomic<void*> wake_{nullptr};   // Windows: an event, made by the first thread that waits
};

}   // namespace prosper::host
