// hidden_pages.hpp on Windows.
#include "host/platform/hidden_pages.hpp"

#if defined(_WIN32)

#include "host/platform/off_stack_faults.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace prosper::host {
namespace {

DWORD windows_protection(int protection) {
    const bool read = (protection & kPageRead) != 0, write = (protection & kPageWrite) != 0;
    if (protection & kPageExecute)
        return write ? PAGE_EXECUTE_READWRITE : read ? PAGE_EXECUTE_READ : PAGE_EXECUTE;
    return write ? PAGE_READWRITE : read ? PAGE_READONLY : PAGE_NOACCESS;
}

// The numbers are taken before any guest runs. The system keeps the first 64 of them in the thread's
// own block, so that no call below allocates.
struct ThreadWords {
    DWORD index[static_cast<size_t>(ThreadWord::kCount)];
    ThreadWords() {
        for (DWORD& i : index) i = TlsAlloc();
    }
};
DWORD thread_word_index(ThreadWord which) {
    static const ThreadWords words;
    return words.index[static_cast<size_t>(which)];
}
[[maybe_unused]] const DWORD g_taken_at_start = thread_word_index(ThreadWord::ResultReader);

// How many threads with this hash are at a SignalSafeLock. Two threads may share an entry: then one
// is spared a moment longer than it needed.
std::atomic<uint32_t> g_at_lock[256];
std::atomic<uint32_t>& at_lock(DWORD thread_id) {
    return g_at_lock[(thread_id >> 2) % std::size(g_at_lock)];
}

}   // namespace

bool can_hide_pages_now() {
    return off_stack_faults_running();
}

bool protect_pages(uint64_t addr, uint64_t bytes, int protection) {
    const DWORD wanted = windows_protection(protection);
    // Before the pages close: the first fault may come at once.
    if (!(protection & kPageWrite)) cover_off_stack_faults(addr, addr + bytes);
    auto* const all = reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
    DWORD old = 0;
    if (VirtualProtect(all, bytes, wanted, &old)) return true;
    // One call cannot span two mappings: take them one at a time.
    const uint64_t end = addr + bytes;
    while (addr < end) {
        auto* const at = reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
        MEMORY_BASIC_INFORMATION region{};
        if (!VirtualQuery(at, &region, sizeof region) || region.State != MEM_COMMIT) return false;
        const uint64_t stop =
            std::min(end, reinterpret_cast<uintptr_t>(region.BaseAddress) + region.RegionSize);
        if (!VirtualProtect(at, stop - addr, wanted, &old)) return false;
        addr = stop;
    }
    return true;
}
bool protect_pages_with_key(uint64_t, uint64_t, int, int) {
    return false;
}

void* map_section_out_of_the_way(void* section, uint64_t bytes) {
    // There is no "map from the top", so ask where that would be. Another thread may take the place.
    for (int tries = 0; tries < 16; ++tries) {
        void* const place =
            VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_TOP_DOWN, PAGE_NOACCESS);
        if (!place) return nullptr;
        VirtualFree(place, 0, MEM_RELEASE);
        if (void* const view =
                MapViewOfFileEx(section, FILE_MAP_ALL_ACCESS, 0, 0, bytes, place))
            return view;
    }
    return nullptr;
}
bool write_backing(BackingHandle backing, uint64_t offset, const void* source, uint64_t bytes) {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(backing) + offset), source, bytes);
    return true;
}
bool backing_equals(BackingHandle backing, uint64_t offset, const void* expected, uint64_t bytes) {
    return std::memcmp(reinterpret_cast<const void*>(static_cast<uintptr_t>(backing) + offset),
                       expected, bytes) == 0;
}

uint64_t signal_safe_now_ns() {
    LARGE_INTEGER now{}, frequency{};
    QueryPerformanceCounter(&now);
    QueryPerformanceFrequency(&frequency);
    const auto ticks = static_cast<uint64_t>(now.QuadPart);
    const auto rate = static_cast<uint64_t>(frequency.QuadPart);
    return ticks / rate * 1'000'000'000u + ticks % rate * 1'000'000'000u / rate;
}
void signal_safe_message(const char* text) {
    DWORD written = 0;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), text, static_cast<DWORD>(std::strlen(text)), &written,
              nullptr);
}

uint64_t thread_word(ThreadWord which) {
    return reinterpret_cast<uintptr_t>(TlsGetValue(thread_word_index(which)));
}
void set_thread_word(ThreadWord which, uint64_t value) {
    TlsSetValue(thread_word_index(which), reinterpret_cast<void*>(static_cast<uintptr_t>(value)));
}

bool thread_uses_signal_safe_lock(unsigned long thread_id) {
    return at_lock(thread_id).load(std::memory_order_acquire) != 0;
}

bool SignalSafeLock::lock(uint64_t patience_ns) {
    const DWORD self = GetCurrentThreadId();
    const void* const identity = reinterpret_cast<const void*>(static_cast<uintptr_t>(self));
    if (holder_.load(std::memory_order_relaxed) == identity) return false;
    // Before the lock is taken: whoever suspends this thread looks after it stands still.
    at_lock(self).fetch_add(1, std::memory_order_acq_rel);
    uint32_t expected = 0;
    if (!word_.compare_exchange_strong(expected, 1, std::memory_order_acquire)) {
        void* wake = wake_.load(std::memory_order_acquire);
        if (!wake) {
            void* const made = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (wake_.compare_exchange_strong(wake, made, std::memory_order_acq_rel))
                wake = made;
            else
                CloseHandle(made);
        }
        constexpr uint64_t kAnnounce = 2'000'000'000u;
        const uint64_t start = signal_safe_now_ns();
        bool announced = false;
        while (word_.exchange(2, std::memory_order_acquire) != 0) {
            WaitForSingleObject(wake, 100);
            const uint64_t waited = signal_safe_now_ns() - start;
            if (waited > kAnnounce && !announced) {
                announced = true;
                signal_safe_message("[deferred-guest-result] a thread has waited 2 s for the "
                                    "hidden-page lock\n");
            }
            if (waited > patience_ns) {
                at_lock(self).fetch_sub(1, std::memory_order_acq_rel);
                return false;
            }
        }
    }
    holder_.store(identity, std::memory_order_relaxed);
    return true;
}

void SignalSafeLock::unlock() {
    holder_.store(nullptr, std::memory_order_relaxed);
    if (word_.exchange(0, std::memory_order_release) == 2)
        SetEvent(wake_.load(std::memory_order_acquire));
    at_lock(GetCurrentThreadId()).fetch_sub(1, std::memory_order_acq_rel);
}

}   // namespace prosper::host

#endif
