// The thread_local runtime: every thread has its own values, and a value is alive until its C++
// destructor has run. On MinGW that runtime is src/host/tls/emutls_win.cpp (#4078); elsewhere the
// platform's own passes the same tests.
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
// after windows.h
#include <psapi.h>
#endif

namespace {

constexpr uint64_t kCookie = 0x6c69766568657265ull;

struct Tracked {
    uint64_t words[8];
    Tracked() {
        for (uint64_t& w : words) w = kCookie;
    }
    bool intact() const {
        for (uint64_t w : words)
            if (w != kCookie) return false;
        return true;
    }
};

std::atomic<int> g_destroyed{0}, g_damaged{0};

struct ChecksItself : Tracked {
    ~ChecksItself() {
        ++g_destroyed;
        if (!intact()) ++g_damaged;
    }
};

// Destroyed before ChecksItself (it is constructed after it). Whatever memory was already given back
// is handed out again here and overwritten.
struct ReusesFreedMemory {
    int used = 1;
    ~ReusesFreedMemory() {
        std::vector<std::vector<unsigned char>> blocks;
        for (size_t size = 8; size <= 256; size += 8)
            for (int i = 0; i < 64; ++i) blocks.emplace_back(size, 0xEE);
    }
};

ChecksItself& checked() {
    thread_local ChecksItself value;
    return value;
}
ReusesFreedMemory& reuser() {
    thread_local ReusesFreedMemory value;
    return value;
}

template <int N>
int& numbered() {
    thread_local int value = N;
    return value;
}
template <int... N>
int sum_of_first_values(std::integer_sequence<int, N...>) {
    return (numbered<N>() + ...);
}
template <int... N>
bool all_kept(std::integer_sequence<int, N...>) {
    ((numbered<N>() = -N), ...);
    return ((numbered<N>() == -N) && ...);
}

struct alignas(64) Wide {
    unsigned char bytes[64];
};
thread_local Wide t_wide;
thread_local char t_text[24] = "initial";

#ifdef _WIN32
constexpr size_t kBigBytes = size_t{8} << 20;
thread_local char t_big[kBigBytes];

[[gnu::noinline]] int later_use() {
    thread_local volatile int value = 7;
    return value;
}

size_t private_bytes() {
    PROCESS_MEMORY_COUNTERS_EX counters{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                         sizeof counters);
    return counters.PrivateUsage;
}
#endif

}   // namespace

TEST(ThreadLocalRuntime, AValueIsAliveWhenItsDestructorRuns) {
    constexpr int kThreads = 32;
    g_destroyed = g_damaged = 0;
    for (int i = 0; i < kThreads; ++i)
        std::thread([] {
            EXPECT_TRUE(checked().intact());
            EXPECT_EQ(reuser().used, 1);
        }).join();
    EXPECT_EQ(g_destroyed, kThreads);
    EXPECT_EQ(g_damaged, 0);
}

// More variables than a thread's block first has room for, in every thread from their initial value.
TEST(ThreadLocalRuntime, ManyVariablesKeepTheirValuesPerThread) {
    using All = std::make_integer_sequence<int, 200>;
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i)
        threads.emplace_back([] {
            EXPECT_EQ(sum_of_first_values(All{}), 199 * 200 / 2);
            EXPECT_TRUE(all_kept(All{}));
        });
    for (std::thread& t : threads) t.join();
    EXPECT_EQ(sum_of_first_values(All{}), 199 * 200 / 2);
}

TEST(ThreadLocalRuntime, AlignmentAndInitialContent) {
    for (int i = 0; i < 16; ++i)
        std::thread([] {
            EXPECT_EQ(reinterpret_cast<uintptr_t>(&t_wide) % 64, 0u);
            for (unsigned char b : t_wide.bytes) EXPECT_EQ(b, 0);
            EXPECT_STREQ(t_text, "initial");
            std::memset(&t_wide, 0xEE, sizeof t_wide);
            std::strcpy(t_text, "changed");
            EXPECT_STREQ(t_text, "changed");
        }).join();
}

#ifdef _WIN32
TEST(ThreadLocalRuntime, AnEndedThreadGivesItsMemoryBack) {
    constexpr int kThreads = 64;
    const size_t before = private_bytes();
    ASSERT_GT(before, 0u);
    for (int i = 0; i < kThreads; ++i)
        std::thread([] {
            volatile char* big = t_big;
            big[kBigBytes - 1] = 1;
        }).join();
    EXPECT_LT(private_bytes(), before + 8 * kBigBytes) << "kept would be " << kThreads << " times";
}

// A variable may be read between a failed Windows call and GetLastError(). Each step reads another
// variable, because the compiler looks an address up once and keeps it.
TEST(ThreadLocalRuntime, AccessKeepsTheLastError) {
    std::thread([] {
        EXPECT_EQ(later_use(), 7);
        SetLastError(1234);
        volatile char first = t_text[0];
        EXPECT_EQ(GetLastError(), 1234u) << "first use in this thread";
        SetLastError(1235);
        const int value = later_use();
        EXPECT_EQ(GetLastError(), 1235u) << "later use";
        EXPECT_EQ(first, 'i');
        EXPECT_EQ(value, 7);
    }).join();
}
#endif
