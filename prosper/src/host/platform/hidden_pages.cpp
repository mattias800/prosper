#include "host/platform/hidden_pages.hpp"

#if defined(__linux__)

#include <cerrno>
#include <csignal>
#include <cstring>
#include <ctime>
#include <initializer_list>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace prosper::host {
namespace {

struct KeepErrno {
    int saved = errno;
    ~KeepErrno() { errno = saved; }
};
thread_local char t_identity;   // its address names the thread without a system call

// The kernel's own mask is 64 bits; faults must still be delivered while the lock is held.
uint64_t hold_back_signals() {
    uint64_t wanted = ~uint64_t{0}, previous = 0;
    for (const int fault : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP})
        wanted &= ~(uint64_t{1} << (fault - 1));
    syscall(SYS_rt_sigprocmask, SIG_BLOCK, &wanted, &previous, sizeof previous);
    return previous;
}
void restore_signals(uint64_t previous) {
    syscall(SYS_rt_sigprocmask, SIG_SETMASK, &previous, nullptr, sizeof previous);
}

}  // namespace

bool can_hide_pages_now() {
    return true;
}

bool protect_pages(uint64_t addr, uint64_t bytes, int protection) {
    const KeepErrno keep;
    return mprotect(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), bytes, protection) == 0;
}

bool protect_pages_with_key(uint64_t addr, uint64_t bytes, int protection, int key) {
    const KeepErrno keep;
    return pkey_mprotect(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), bytes, protection,
                         key) == 0;
}

bool write_backing(BackingHandle backing, uint64_t offset, const void* source, uint64_t bytes) {
    const KeepErrno keep;
    const int fd = static_cast<int>(backing);
    const auto* at = static_cast<const uint8_t*>(source);
    while (bytes) {
        const ssize_t written = pwrite(fd, at, bytes, static_cast<off_t>(offset));
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return false;
        offset += static_cast<uint64_t>(written);
        at += written;
        bytes -= static_cast<uint64_t>(written);
    }
    return true;
}

bool backing_equals(BackingHandle backing, uint64_t offset, const void* expected, uint64_t bytes) {
    const KeepErrno keep;
    const int fd = static_cast<int>(backing);
    uint8_t have[4096];
    return bytes <= sizeof have &&
           pread(fd, have, bytes, static_cast<off_t>(offset)) == static_cast<ssize_t>(bytes) &&
           std::memcmp(have, expected, bytes) == 0;
}

uint64_t signal_safe_now_ns() {
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<uint64_t>(now.tv_sec) * 1'000'000'000u + static_cast<uint64_t>(now.tv_nsec);
}
void signal_safe_message(const char* text) {
    const KeepErrno keep;
    (void)!write(STDERR_FILENO, text, std::strlen(text));
}

bool SignalSafeLock::lock(uint64_t patience_ns) {
    if (holder_.load(std::memory_order_relaxed) == &t_identity) return false;
    const KeepErrno keep;
    const uint64_t held_back = hold_back_signals();
    uint32_t expected = 0;
    if (!word_.compare_exchange_strong(expected, 1, std::memory_order_acquire)) {
        constexpr uint64_t kAnnounce = 2'000'000'000u;
        const uint64_t start = signal_safe_now_ns();
        bool announced = false;
        while (word_.exchange(2, std::memory_order_acquire) != 0) {
            const timespec slice{0, 100'000'000};
            syscall(SYS_futex, &word_, FUTEX_WAIT_PRIVATE, 2, &slice, nullptr, 0);
            const uint64_t waited = signal_safe_now_ns() - start;
            if (waited > kAnnounce && !announced) {
                announced = true;
                signal_safe_message("[deferred-guest-result] a thread has waited 2 s for the "
                                    "hidden-page lock\n");
            }
            if (waited > patience_ns) {
                restore_signals(held_back);
                return false;
            }
        }
    }
    held_back_ = held_back;
    holder_.store(&t_identity, std::memory_order_relaxed);
    return true;
}

void SignalSafeLock::unlock() {
    const KeepErrno keep;
    const uint64_t held_back = held_back_;
    holder_.store(nullptr, std::memory_order_relaxed);
    if (word_.exchange(0, std::memory_order_release) == 2)
        syscall(SYS_futex, &word_, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
    restore_signals(held_back);
}

}  // namespace prosper::host

#elif !defined(_WIN32)

#include <sys/mman.h>
#include <thread>

namespace prosper::host {

bool can_hide_pages_now() {
    return false;
}
bool protect_pages(uint64_t addr, uint64_t bytes, int protection) {
    return mprotect(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), bytes, protection) == 0;
}

// Nothing is ever hidden here, so of the rest only the lock has to work.
bool protect_pages_with_key(uint64_t, uint64_t, int, int) {
    return false;
}
bool write_backing(BackingHandle, uint64_t, const void*, uint64_t) {
    return false;
}
bool backing_equals(BackingHandle, uint64_t, const void*, uint64_t) {
    return false;
}
uint64_t signal_safe_now_ns() {
    return 0;
}
void signal_safe_message(const char*) {}

bool SignalSafeLock::lock(uint64_t) {
    uint32_t expected = 0;
    while (!word_.compare_exchange_weak(expected, 1, std::memory_order_acquire)) {
        expected = 0;
        std::this_thread::yield();
    }
    return true;
}
void SignalSafeLock::unlock() {
    word_.store(0, std::memory_order_release);
}

}  // namespace prosper::host

#endif

#if !defined(_WIN32)
namespace prosper::host {
namespace {
thread_local uint64_t t_words[static_cast<size_t>(ThreadWord::kCount)];
}
uint64_t thread_word(ThreadWord which) {
    return t_words[static_cast<size_t>(which)];
}
void set_thread_word(ThreadWord which, uint64_t value) {
    t_words[static_cast<size_t>(which)] = value;
}
}  // namespace prosper::host
#endif
