// A function the guest hands to a library call is guest code: it must find the guest's thread-local
// storage behind %fs, not the host's. Each handler here is entered on the host %fs of a thread that
// owns a guest thread block, as an import stub enters it, and the function it calls records its %fs.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "host/abi/guest_callback.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>

#if defined(__linux__)
#include <sys/auxv.h>
#endif

#if !defined(__linux__)
TEST(CallGuestPlatform, NeedsLinux) {
    GTEST_SKIP() << "the import boundary switches %fs on Linux only";
}
#else
namespace {

using Fn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

uint64_t read_fs() {
    uint64_t fs;
    __asm__ volatile("rdfsbase %0" : "=r"(fs));
    return fs;
}

Fn handler(const std::string& nid) {
    static const bool registered = [] {
        prosper::register_builtin_hle();
        return true;
    }();
    (void)registered;
    return reinterpret_cast<Fn>(prosper::Hle::lookup(nid));
}

uint64_t addr(const void* p) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}
template <class R, class... A>
uint64_t addr(R (*f)(A...)) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(f));
}

std::atomic<uint64_t> g_seen;
std::atomic<int> g_calls;

// Built without a stack guard: it runs on a %fs whose guard word is not the host's.
#define GUEST_FUNCTION __attribute__((no_stack_protector))

GUEST_FUNCTION void note() {
    g_seen = read_fs();
    ++g_calls;
}
GUEST_FUNCTION void once() {
    note();
}
GUEST_FUNCTION int execute_once(void*, void* arg, void**) {
    note();
    *static_cast<int*>(arg) = 7;
    return 1;
}
GUEST_FUNCTION int compare(const void* a, const void* b) {
    note();
    return *static_cast<const int*>(a) - *static_cast<const int*>(b);
}
struct CommandBuffer {
    uint32_t *bottom, *top, *up, *down;
    bool (*full)(CommandBuffer*, uint32_t, void*);
    void* user;
    uint32_t reserved;
};
GUEST_FUNCTION bool grow(CommandBuffer* buffer, uint32_t, void* fresh) {
    note();
    buffer->bottom = buffer->up = static_cast<uint32_t*>(fresh);
    buffer->top = buffer->down = buffer->bottom + 64;
    return true;
}
// rax is wider than bool: only its low byte is the answer.
GUEST_FUNCTION uint64_t decline(CommandBuffer*, uint32_t, void*) {
    note();
    return 0xabcd00;
}

// Runs `call` on a thread with a guest thread block, on the host %fs. Expects the guest function it
// reaches to have run on the block's %fs and the host's to be back afterwards.
void expect_guest_storage(const char* what, const std::function<void()>& call) {
    SCOPED_TRACE(what);
    g_seen = 0;
    g_calls = 0;
    uint64_t block = 0, before = 0, after = 0;
    std::thread([&] {
        before = read_fs();
        block = prosper::guest_tls_activate_thread();
        __asm__ volatile("wrfsbase %0" : : "r"(before));
        call();
        after = read_fs();
    }).join();
    ASSERT_NE(block, 0u);
    EXPECT_GT(g_calls.load(), 0);
    EXPECT_EQ(g_seen.load(), block);
    EXPECT_EQ(after, before);
}

class CallGuest : public ::testing::Test {
protected:
    void SetUp() override {
        prosper::guest_tls_set_templates(nullptr, 0);
        if (!prosper::guest_tls_enabled() || (getauxval(AT_HWCAP2) & 2u) == 0)
            GTEST_SKIP() << "needs guest thread blocks and FSGSBASE";
    }
};

TEST_F(CallGuest, LibraryCallsRunTheGuestsFunctionOnItsOwnStorage) {
    using prosper::nid_hash;
    const Fn pthread_once = handler(nid_hash("scePthreadOnce"));
    const Fn std_once = handler(nid_hash("_ZSt13_Execute_onceRSt9once_flagPFiPvS1_PS1_ES1_"));
    const Fn sort = handler(nid_hash("qsort"));
    const Fn search = handler(nid_hash("bsearch"));
    const Fn nop = handler("LtTouSCZjHM");   // sceAgcCbNop
    ASSERT_TRUE(pthread_once && std_once && sort && search && nop);

    expect_guest_storage("scePthreadOnce", [&] {
        uint32_t control[4] = {};
        EXPECT_EQ(pthread_once(addr(control), addr(once), 0, 0, 0, 0), 0u);
        EXPECT_EQ(pthread_once(addr(control), addr(once), 0, 0, 0, 0), 0u);
        EXPECT_EQ(g_calls.load(), 1);
    });
    expect_guest_storage("std::call_once", [&] {
        uint32_t flag[4] = {};
        int value = 0;
        EXPECT_EQ(std_once(addr(flag), addr(execute_once), addr(&value), 0, 0, 0), 1u);
        EXPECT_EQ(value, 7);
    });
    int words[5] = {5, 3, 9, 1, 4};
    expect_guest_storage("qsort", [&] { sort(addr(words), 5, 4, addr(compare), 0, 0); });
    EXPECT_TRUE(words[0] == 1 && words[1] == 3 && words[2] == 4 && words[3] == 5 && words[4] == 9);
    expect_guest_storage("bsearch", [&] {
        const int key = 9;
        EXPECT_EQ(search(addr(&key), addr(words), 5, 4, addr(compare), 0), addr(&words[4]));
    });
    expect_guest_storage("a full command buffer", [&] {
        static uint32_t small[1], fresh[64];
        CommandBuffer buffer{small, small + 1, small + 1, small + 1, grow, fresh, 0};
        EXPECT_NE(nop(addr(&buffer), 2, 0, 0, 0, 0), 0u);
        EXPECT_GT(buffer.up, fresh);
    });
    expect_guest_storage("a command buffer that cannot grow", [&] {
        static uint32_t small[1];
        CommandBuffer buffer{small, small + 1, small + 1, small + 1, nullptr, nullptr, 0};
        buffer.full = reinterpret_cast<decltype(buffer.full)>(decline);
        EXPECT_EQ(nop(addr(&buffer), 2, 0, 0, 0, 0), 0u);
    });
}

TEST_F(CallGuest, WithoutAGuestBlockTheCallIsMadeAsItIs) {
    std::thread([] {
        const uint64_t host = read_fs();
        g_seen = 0;
        prosper::call_guest(addr(once));
        EXPECT_EQ(g_seen.load(), host);
    }).join();
}

uint32_t g_key;
std::atomic<uint64_t> g_entry_fs;
Fn g_set_specific;

GUEST_FUNCTION void destroy(void*) {
    note();
}
GUEST_FUNCTION void* thread_entry(void*) {
    const uint64_t guest = read_fs();
    g_entry_fs = guest;
    // A game reaches the library through a stub, which puts the host's %fs in place.
    const uint64_t host = *reinterpret_cast<uint64_t*>(guest + 0x100);
    __asm__ volatile("wrfsbase %0" : : "r"(host));
    g_set_specific(g_key, 0x1234, 0, 0, 0, 0);
    __asm__ volatile("wrfsbase %0" : : "r"(guest));
    return nullptr;
}

TEST_F(CallGuest, AKeyDestructorStillHasTheThreadsStorage) {
    using prosper::nid_hash;
    const Fn create_key = handler(nid_hash("scePthreadKeyCreate"));
    const Fn delete_key = handler(nid_hash("scePthreadKeyDelete"));
    const Fn create = handler(nid_hash("scePthreadCreate"));
    const Fn join = handler(nid_hash("scePthreadJoin"));
    g_set_specific = handler(nid_hash("scePthreadSetspecific"));
    ASSERT_TRUE(create_key && delete_key && create && join && g_set_specific);
    ASSERT_EQ(create_key(addr(&g_key), addr(destroy), 0, 0, 0, 0), 0u);
    g_calls = 0;
    uint64_t thread = 0;
    ASSERT_EQ(create(addr(&thread), 0, addr(thread_entry), 0, 0, 0), 0u);
    ASSERT_EQ(join(thread, 0, 0, 0, 0, 0), 0u);
    EXPECT_EQ(g_calls.load(), 1);
    EXPECT_NE(g_entry_fs.load(), 0u);
    EXPECT_EQ(g_seen.load(), g_entry_fs.load());
    EXPECT_EQ(delete_key(g_key, 0, 0, 0, 0, 0), 0u);
}

}   // namespace
#endif
