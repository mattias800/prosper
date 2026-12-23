// Threads that end while nobody joins them must not cost a LATER thread its life (#5630).
//
// winpthreads recycles the record of a thread that was detached after it ended, while the OS thread
// is still exiting; the exiting thread then cleans up the record's next owner. The window is a few
// microseconds wide, so counting losses would need thousands of threads and still be a coin flip.
// The guest test below holds the window open instead: a TLS callback that runs before winpthreads'
// own stalls the exiting thread, so the old behaviour fails on every run.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/kernel/guest_thread_handle.hpp"
#include "host/platform/detached_thread.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <pthread.h>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

using namespace std::chrono_literals;

template <class Predicate>
bool eventually(Predicate ready) {
    const auto end = std::chrono::steady_clock::now() + 10s;
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= end) return false;
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

#ifdef _WIN32

std::atomic<DWORD> g_stall_thread{0};
std::atomic<bool> g_stalled{false};
std::atomic<bool> g_release{false};

// This test comes first: the one below leaves a free list too long to reach the end of.
//
// Runs inside the exiting thread after winpthreads marked it ended and before winpthreads' own TLS
// callback. It holds the loader lock, so no thread created meanwhile can start until it returns.
void NTAPI stall_exit(PVOID, DWORD reason, PVOID) {
    if (reason != DLL_THREAD_DETACH || GetCurrentThreadId() != g_stall_thread.load()) return;
    g_stalled.store(true);
    for (int i = 0; i < 5000 && !g_release.load(); ++i) Sleep(1);
}

// The linker sorts .CRT$XL* by suffix: B comes before winpthreads' F.
extern "C" __attribute__((section(".CRT$XLB"), used))
const PIMAGE_TLS_CALLBACK prosper_test_stall_exit_callback = stall_exit;

__attribute__((sysv_abi)) uint64_t guest_entry_ends_at_once(uint64_t) {
    g_stall_thread.store(GetCurrentThreadId());
    return 0;
}

void* count_native_thread(void* counter) {
    static_cast<std::atomic<int>*>(counter)->fetch_add(1);
    return nullptr;
}

TEST(GuestThreadDetach, DetachingAnEndedThreadLosesNoLaterThread) {
    prosper::register_builtin_hle();
    const auto create = prosper::Hle::lookup(prosper::nid_hash("scePthreadCreate"));
    const auto detach = prosper::Hle::lookup(prosper::nid_hash("scePthreadDetach"));
    ASSERT_TRUE(create && detach);

    struct ReleaseStall {   // also when an assertion returns early
        ~ReleaseStall() { g_release.store(true); }
    } release_stall;
    uint64_t handle = 0;
    ASSERT_EQ(create((uint64_t)(uintptr_t)&handle, 0,
                     (uint64_t)(uintptr_t)&guest_entry_ends_at_once, 0, 0, 0),
              0u);
    ASSERT_TRUE(eventually([] { return g_stalled.load(); })) << "the exit window never opened";

    EXPECT_EQ(detach(handle, 0, 0, 0, 0, 0), 0u);

    // More threads than the free list holds, so one of them gets the ended thread's record if the
    // detach put it back. Detached ones, because the exiting thread wipes only those records.
    constexpr int kLater = 32;
    static std::atomic<int> ran{0};
    pthread_attr_t attr;
    ASSERT_EQ(pthread_attr_init(&attr), 0);
    ASSERT_EQ(pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED), 0);
    int created = 0;
    for (int i = 0; i < kLater; ++i) {
        pthread_t later{};
        created += pthread_create(&later, &attr, count_native_thread, &ran) == 0;
    }
    pthread_attr_destroy(&attr);
    g_release.store(true);
    EXPECT_EQ(created, kLater);
    EXPECT_TRUE(eventually([&] { return ran.load() == created; }))
        << ran.load() << " of " << created << " later threads ran";
}

std::atomic<bool> g_let_guests_end{false};

__attribute__((sysv_abi)) uint64_t guest_entry_waits(uint64_t) {
    while (!g_let_guests_end.load()) Sleep(1);
    return 0;
}

__attribute__((sysv_abi)) uint64_t guest_entry_returns(uint64_t) {
    return 0;
}

DWORD process_handles() {
    DWORD count = 0;
    GetProcessHandleCount(GetCurrentProcess(), &count);
    return count;
}

// The native detach happens later than the guest's call, so a lost one would only show as a leak:
// each thread keeps its Windows handle until it is detached or joined.
TEST(GuestThreadDetach, RunningAndEndedThreadsBothReleaseTheirNativeHandle) {
    prosper::register_builtin_hle();
    const auto create = prosper::Hle::lookup(prosper::nid_hash("scePthreadCreate"));
    const auto detach = prosper::Hle::lookup(prosper::nid_hash("scePthreadDetach"));
    ASSERT_TRUE(create && detach);
    constexpr DWORD kThreads = 64;

    for (const bool detach_while_running : {true, false}) {
        SCOPED_TRACE(detach_while_running ? "detached while running" : "detached after ending");
        g_let_guests_end.store(false);
        const DWORD before = process_handles();
        uint64_t handles[kThreads]{};
        for (uint64_t& handle : handles) {
            const auto entry = detach_while_running ? &guest_entry_waits : &guest_entry_returns;
            ASSERT_EQ(create((uint64_t)(uintptr_t)&handle, 0, (uint64_t)(uintptr_t)entry, 0, 0, 0),
                      0u);
        }
        if (!detach_while_running) {
            for (const uint64_t handle : handles) {
                pthread_t host{};
                ASSERT_TRUE(prosper::hle::guest_thread_handle_resolve(handle, &host));
                const auto native = (HANDLE)pthread_gethandle(host);
                ASSERT_EQ(WaitForSingleObject(native, 10000), WAIT_OBJECT_0);
            }
        }
        for (const uint64_t handle : handles) EXPECT_EQ(detach(handle, 0, 0, 0, 0, 0), 0u);
        g_let_guests_end.store(true);
        // Half, not zero: the process may open a few unrelated handles meanwhile.
        EXPECT_TRUE(eventually([&] { return process_handles() < before + kThreads / 2; }))
            << process_handles() - before << " handles left from " << kThreads << " threads";
    }
}

#endif   // _WIN32

// With std::thread(...).detach() inside the helper this fails in some runs, not in every run.
TEST(DetachedThread, RunsEveryBody) {
    constexpr int kThreads = 2000;
    const auto ran = std::make_shared<std::atomic<int>>(0);
    for (int i = 0; i < kThreads; ++i)
        prosper::host::start_detached_thread([ran] { ran->fetch_add(1); });
    EXPECT_TRUE(eventually([&] { return ran->load() == kThreads; })) << ran->load() << " ran";
}

}   // namespace
