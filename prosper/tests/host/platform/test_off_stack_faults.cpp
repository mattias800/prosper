// A page fault handled through the fault helper leaves the faulting thread's stack, registers and
// flags alone. The control is the ordinary Windows route, which must be seen to damage the 128 bytes
// below the stack pointer: without that the checks here could not see anything.
#include "host/platform/off_stack_faults.hpp"

#include <gtest/gtest.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <thread>
#include <vector>

// A leaf as guest code has them: live values below RSP, in vector registers and in the flags, and a
// store that faults. Returns the damaged words, plus 1000 for a vector register, 2000 for the carry.
extern "C" uint64_t prosper_test_red_zone_leaf(uint64_t* target);
__asm__(R"(
    .text
    .globl prosper_test_red_zone_leaf
prosper_test_red_zone_leaf:
    movabsq $0x1122334455667788, %rax
    movq %rax, %xmm4
    vpbroadcastq %xmm4, %ymm5
    vmovdqa %ymm5, %ymm4
    xorl %edx, %edx
1:  movq %rax, -128(%rsp,%rdx,8)
    incl %edx
    cmpl $16, %edx
    jne 1b
    stc
    movq %rax, (%rcx)
    movl $0, %r8d
    jc 2f
    addl $2000, %r8d
2:  xorl %edx, %edx
3:  cmpq %rax, -128(%rsp,%rdx,8)
    je 4f
    incl %r8d
4:  incl %edx
    cmpl $16, %edx
    jne 3b
    movq %rax, %xmm3
    vpbroadcastq %xmm3, %ymm3
    vpcmpeqq %ymm3, %ymm5, %ymm5
    vpcmpeqq %ymm3, %ymm4, %ymm4
    vpand %ymm4, %ymm5, %ymm5
    vpmovmskb %ymm5, %r9d
    cmpl $-1, %r9d
    je 5f
    addl $1000, %r8d
5:  vzeroupper
    movq %r8, %rax
    ret
)");

namespace {

using namespace prosper::host;
constexpr size_t kPage = 0x1000, kPages = 256;

struct Seen {
    std::atomic<uint64_t> handled{0}, ordinary{0}, reads{0}, writes{0};
    std::atomic<bool> decline{false}, open_and_decline{false};
} g_seen;
uint8_t* g_pages = nullptr;

bool ours(uint64_t address) {
    return address - reinterpret_cast<uintptr_t>(g_pages) < kPages * kPage;
}
void open_page(uint64_t address) {
    DWORD old = 0;
    VirtualProtect(reinterpret_cast<void*>(address & ~(kPage - 1)), kPage, PAGE_READWRITE, &old);
}
bool on_fault(const OffStackFault& fault) {
    // The registers a handler may change: the thunk has to put them back.
    __asm__ volatile("vpxor %%ymm4, %%ymm4, %%ymm4; vpxor %%ymm5, %%ymm5, %%ymm5" ::
                         : "xmm4", "xmm5");
    if (g_seen.open_and_decline) open_page(fault.address);
    if (g_seen.open_and_decline || g_seen.decline || !ours(fault.address)) return false;
    (fault.write ? g_seen.writes : g_seen.reads)++;
    g_seen.handled++;
    open_page(fault.address);
    return true;
}
LONG CALLBACK ordinary(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD& record = *info->ExceptionRecord;
    if (record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || !ours(record.ExceptionInformation[1]))
        return EXCEPTION_CONTINUE_SEARCH;
    g_seen.ordinary++;
    open_page(record.ExceptionInformation[1]);
    return EXCEPTION_CONTINUE_EXECUTION;
}
uint64_t fault_on(size_t page, DWORD protection = PAGE_READONLY) {
    DWORD old = 0;
    VirtualProtect(g_pages + page * kPage, kPage, protection, &old);
    return prosper_test_red_zone_leaf(reinterpret_cast<uint64_t*>(g_pages + page * kPage + 64));
}

class OffStackFaults : public testing::Test {
protected:
    static void SetUpTestSuite() {
        g_pages = static_cast<uint8_t*>(
            VirtualAlloc(nullptr, kPages * kPage, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        AddVectoredExceptionHandler(1, ordinary);
        ASSERT_TRUE(start_off_stack_faults(on_fault));
    }
    static void cover() {
        cover_off_stack_faults(reinterpret_cast<uintptr_t>(g_pages),
                               reinterpret_cast<uintptr_t>(g_pages) + kPages * kPage);
    }
    void SetUp() override {
        g_seen.handled = g_seen.ordinary = g_seen.reads = g_seen.writes = 0;
        g_seen.decline = g_seen.open_and_decline = false;
    }
};

// First, while nothing is covered: the ordinary route, and proof that the leaf sees its damage.
TEST_F(OffStackFaults, AnUncoveredFaultTakesTheOrdinaryRouteAndDamagesTheRedZone) {
    EXPECT_GT(fault_on(0) % 1000, 0u);
    EXPECT_EQ(g_seen.ordinary, 1u);
    EXPECT_EQ(g_seen.handled, 0u);
}

TEST_F(OffStackFaults, ACoveredFaultLeavesStackRegistersAndFlagsAlone) {
    cover();
    for (size_t i = 0; i < 500; ++i) ASSERT_EQ(fault_on(i % kPages), 0u) << i;
    EXPECT_EQ(g_seen.handled, 500u);
    EXPECT_EQ(g_seen.writes, 500u);
    EXPECT_EQ(g_seen.ordinary, 0u);
}

TEST_F(OffStackFaults, AReadIsReportedAsOne) {
    cover();
    DWORD old = 0;
    g_pages[3 * kPage] = 42;
    VirtualProtect(g_pages + 3 * kPage, kPage, PAGE_NOACCESS, &old);
    EXPECT_EQ(static_cast<volatile uint8_t*>(g_pages)[3 * kPage], 42);
    EXPECT_EQ(g_seen.reads, 1u);
}

TEST_F(OffStackFaults, ADeclinedFaultReachesTheOrdinaryHandlersOnce) {
    cover();
    g_seen.decline = true;
    fault_on(1);
    EXPECT_EQ(g_seen.ordinary, 1u);
    g_seen.decline = false;
    EXPECT_EQ(fault_on(1), 0u);   // the decline was for one fault only
    EXPECT_EQ(g_seen.ordinary, 1u);
}

// Another thread opened the page before the handler looked: nobody claims the fault, and the access
// succeeds. The next fault of the thread must not pay for it with its red zone.
TEST_F(OffStackFaults, ADeclinedFaultThatCuredItselfLeavesNothingBehind) {
    cover();
    for (size_t round = 0; round < 4; ++round) {
        g_seen.open_and_decline = true;
        EXPECT_EQ(fault_on(1), 0u);
        g_seen.open_and_decline = false;
        EXPECT_EQ(fault_on(round % 2 ? 1 : 2), 0u);
    }
    EXPECT_EQ(g_seen.ordinary, 0u);
    EXPECT_EQ(g_seen.handled, 4u);
    // Again and again at one place, until the decline is written down after all: it is for that
    // instruction and address only.
    g_seen.open_and_decline = true;
    for (int i = 0; i < 9; ++i) EXPECT_EQ(fault_on(1), 0u) << i;
    g_seen.open_and_decline = false;
    EXPECT_EQ(fault_on(2), 0u);
    EXPECT_EQ(g_seen.ordinary, 0u);
}

TEST_F(OffStackFaults, ThreadsFaultTogetherAndComeAndGo) {
    cover();
    std::atomic<uint64_t> damaged{0};
    for (int generation = 0; generation < 3; ++generation) {
        std::vector<std::thread> threads;
        threads.reserve(16);
        for (size_t t = 0; t < 16; ++t)
            threads.emplace_back([&, t] {
                for (size_t i = 0; i < 40; ++i) damaged += fault_on(t * 16 + i % 16);
            });
        for (auto& thread : threads) thread.join();
    }
    EXPECT_EQ(damaged, 0u);
    EXPECT_EQ(g_seen.handled, 3u * 16 * 40);
    EXPECT_EQ(g_seen.ordinary, 0u);
}

TEST_F(OffStackFaults, OnlyHandlerStacksAreCalledThat) {
    int here = 0;
    EXPECT_FALSE(on_off_stack_fault_stack(reinterpret_cast<uintptr_t>(&here)));
}

// Under a debugger Windows raises this instead of just answering FALSE.
TEST_F(OffStackFaults, ABadHandleIsStillOnlyAnError) {
    EXPECT_FALSE(CloseHandle(reinterpret_cast<HANDLE>(uintptr_t{0x7ffffff0})));
}

// A crash must still reach the program's own report, which Windows skips under a debugger.
LONG WINAPI report(EXCEPTION_POINTERS*) {
    std::fputs("own crash report\n", stderr);
    std::_Exit(7);
}
int overflow_stack(int depth) {   // NOLINT(misc-no-recursion): the point of it
    volatile char block[4096];
    block[depth % 4096] = static_cast<char>(depth);
    return overflow_stack(depth + 1) + block[0];
}
using OffStackFaultsDeathTest = OffStackFaults;
TEST_F(OffStackFaultsDeathTest, ACrashStillWritesItsOwnReport) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            SetUnhandledExceptionFilter(report);
            *reinterpret_cast<volatile int*>(uintptr_t{16}) = 1;
        },
        testing::ExitedWithCode(7), "own crash report");
}
TEST_F(OffStackFaultsDeathTest, SoDoesARaisedException) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            SetUnhandledExceptionFilter(report);
            RaiseException(0xe0000001, 0, 0, nullptr);
            std::_Exit(9);   // it must not simply return
        },
        testing::ExitedWithCode(7), "own crash report");
}
LONG WINAPI report_breakpoint(EXCEPTION_POINTERS* info) {
    const auto* const at = static_cast<const uint8_t*>(info->ExceptionRecord->ExceptionAddress);
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_BREAKPOINT || *at != 0xcc) std::_Exit(6);
    return report(info);
}
TEST_F(OffStackFaultsDeathTest, SoDoesABreakpointAndNamesItsPlace) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            SetUnhandledExceptionFilter(report_breakpoint);
            __asm__ volatile("int3");
            std::_Exit(9);
        },
        testing::ExitedWithCode(7), "own crash report");
}
TEST_F(OffStackFaultsDeathTest, SoDoesABreakpointThatWasRaised) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            SetUnhandledExceptionFilter(report);
            RaiseException(EXCEPTION_BREAKPOINT, 0, 0, nullptr);
            std::_Exit(9);
        },
        testing::ExitedWithCode(7), "own crash report");
}
TEST_F(OffStackFaultsDeathTest, SoDoesAStackOverflow) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            SetUnhandledExceptionFilter(report);
            ULONG spare = 0x10000;
            SetThreadStackGuarantee(&spare);
            overflow_stack(1);
        },
        testing::ExitedWithCode(7), "own crash report");
}
TEST_F(OffStackFaultsDeathTest, AnUncaughtCppExceptionTerminates) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            std::set_terminate([] {
                std::fputs("terminate\n", stderr);
                std::_Exit(8);
            });
            std::thread([] { throw 1; }).join();
        },
        testing::ExitedWithCode(8), "terminate");
}

// Windows cannot call any handler on a stack that is not there, so the program ends without a word of
// its own. The helper is the only one that can say why.
TEST_F(OffStackFaultsDeathTest, ACrashWithoutAUsableStackIsStillNamed) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            SetUnhandledExceptionFilter(report);
            __asm__ volatile("movl $0x10000, %%esp\n\t"
                             "movl $1, (%%rax)"
                             :
                             : "a"(uintptr_t{16})
                             : "memory");
        },
        testing::ExitedWithCode(static_cast<int>(EXCEPTION_ACCESS_VIOLATION)),
        "nobody handled exception 0xc0000005");
}

// Last: what is left when the helper dies is the ordinary route, not a stopped process.
TEST_F(OffStackFaults, WithoutItsHelperTheProcessGoesOn) {
    cover();
    ASSERT_TRUE(off_stack_faults_running());
    ASSERT_TRUE(stop_off_stack_fault_helper_for_test());
    EXPECT_FALSE(off_stack_faults_running());
    fault_on(2);
    EXPECT_EQ(g_seen.ordinary, 1u);
}

}   // namespace
