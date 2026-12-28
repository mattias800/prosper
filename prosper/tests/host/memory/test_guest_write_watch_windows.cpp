// The write watch on Windows: the shared tracker over real section views, with its faults handled
// through the fault helper. What the tracker itself does is tested on Linux (test_guest_write_watch,
// _index); here it is the page protection, the fault route and the calls Windows treats differently.
#include "fixtures/test_scratch.h"
#include "gpu/execute/gpu_execute.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "host/memory/guest_memory_copy.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "host/platform/off_stack_faults.hpp"

#include <gtest/gtest.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <future>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace prosper::host;
using Query = GuestWriteWatchQuery;
constexpr uint64_t kPage = 0x1000, kSize = 0x40000, kPhys = 0x10000000;
constexpr uint32_t kRead = 1, kReadWrite = 3, kAll = 7;

DWORD protection_of(const void* at) {
    MEMORY_BASIC_INFORMATION info{};
    return VirtualQuery(at, &info, sizeof info) ? info.Protect : 0;
}

class WriteWatchWindows : public testing::Test {
protected:
    static void SetUpTestSuite() {
        ASSERT_TRUE(start_off_stack_faults([](const OffStackFault& fault) {
            return fault.write && guest_write_watch_handle_fault(fault.address);
        }));
        guest_write_watch_set_fault_onstack(true);
        prosper::register_builtin_hle();
    }
    static uint64_t call(const char* name, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) {
        const prosper::HleFn fn = prosper::Hle::lookup(prosper::nid_hash(name));
        return fn ? fn(a, b, c, 0, 0, 0) : ~uint64_t{0};
    }
    void SetUp() override {
        section_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_EXECUTE_READWRITE, 0,
                                      kSize, nullptr);
        ASSERT_NE(section_, nullptr);
        for (uint8_t*& view : views_) {
            view = static_cast<uint8_t*>(
                MapViewOfFile(section_, FILE_MAP_ALL_ACCESS | FILE_MAP_EXECUTE, 0, 0, kSize));
            ASSERT_NE(view, nullptr);
            DWORD old = 0;
            VirtualProtect(view, kSize, PAGE_READWRITE, &old);
            guest_write_watch_notify_direct_mapping_added(address(view), kSize, kPhys, kReadWrite);
        }
    }
    void TearDown() override {
        for (uint8_t* view : views_) {
            guest_write_watch_notify_direct_mapping_removed(address(view), kSize);
            UnmapViewOfFile(view);
        }
        CloseHandle(section_);
    }
    static uint64_t address(const void* at) { return reinterpret_cast<uintptr_t>(at); }
    uint64_t far_from_both_views() const {
        constexpr uint64_t kFar = 64ull << 20;
        const uint64_t at = address(views_[0]) + kFar;
        return at / kFar == address(views_[1]) / kFar ? at + kFar : at;
    }
    // Changes the view the way the guest's mprotect does.
    static void protect(uint8_t* view, DWORD windows, uint32_t guest) {
        DWORD old = 0;
        ASSERT_TRUE(VirtualProtect(view, kSize, windows, &old));
        guest_write_watch_notify_direct_mapping_protection(address(view), kSize, guest);
    }

    HANDLE section_ = nullptr;
    std::array<uint8_t*, 2> views_{};
};

TEST_F(WriteWatchWindows, AStoreThroughEitherAliasIsSeenOnce) {
    for (uint8_t* view : views_) {
        GuestWriteWatch watch = GuestWriteWatch::create(address(views_[0]) + 0x100, 0x5000);
        ASSERT_TRUE(static_cast<bool>(watch));
        EXPECT_EQ(watch.query(), Query::Unchanged);
        EXPECT_EQ(protection_of(view + kPage), DWORD{PAGE_READONLY});
        const uint64_t faults = guest_write_watch_stats().faults;
        for (int i = 0; i < 100; ++i) *static_cast<volatile uint8_t*>(view + kPage + i) = 7;
        EXPECT_EQ(watch.query(), Query::Dirty);
        EXPECT_EQ(guest_write_watch_stats().faults, faults + 1);
        EXPECT_TRUE(watch.rearm());
        EXPECT_EQ(watch.query(), Query::Unchanged);
        watch.reset();
        EXPECT_EQ(protection_of(view + kPage), DWORD{PAGE_READWRITE});
    }
}

TEST_F(WriteWatchWindows, AStoreBesideTheRangeLeavesItUnchanged) {
    GuestWriteWatch watch = GuestWriteWatch::create(address(views_[0]), 2 * kPage);
    views_[1][2 * kPage] = 1;
    EXPECT_EQ(watch.query(), Query::Unchanged);
}

// Games poll functions that write a few bytes to a stack. Kena's audio thread kept the watches' lock
// from the renderer with that.
TEST_F(WriteWatchWindows, OnlyAnAnnouncementNearAWatchedPageLooksForOne) {
    const auto unwatched = [] { return guest_write_watch_stats().host_write_no_alias; };
    const uint64_t far_away = far_from_both_views();
    for (uint8_t* view : views_) {
        GuestWriteWatch watch = GuestWriteWatch::create(address(views_[0]), 2 * kPage);
        uint64_t before = unwatched();
        guest_write_watch_notify_host_write(far_away, 4);
        EXPECT_EQ(unwatched(), before + 1);
        EXPECT_EQ(watch.query(), Query::Unchanged);
        // Both views of the watched page are near it, and so is a range that only ends there.
        before = unwatched();
        guest_write_watch_notify_host_write(address(view) - (8ull << 20), (8ull << 20) + 1);
        EXPECT_EQ(unwatched(), before);
        EXPECT_EQ(watch.query(), Query::Dirty);
        EXPECT_EQ(protection_of(view), DWORD{PAGE_READWRITE});
        watch.reset();
        guest_write_watch_notify_host_write(address(view), 4);
        EXPECT_EQ(unwatched(), before + 1);
    }
}

TEST_F(WriteWatchWindows, AnAnnouncementFarFromEveryWatchedPageDoesNotWaitForTheLock) {
    GuestWriteWatch watch = GuestWriteWatch::create(address(views_[0]), 2 * kPage);
    const uint64_t far_away = far_from_both_views();
    std::future<void> announced;   // outlives the lock below, so that a failure ends the test
    const prosper::host::GuestWriteWatchPublication holds_the_lock(address(views_[0]), 4);
    ASSERT_TRUE(holds_the_lock);
    announced =
        std::async(std::launch::async, [&] { guest_write_watch_notify_host_write(far_away, 4); });
    EXPECT_EQ(announced.wait_for(std::chrono::seconds(10)), std::future_status::ready);
}

// A movie decoder fills a watched frame from start to end: one fault, not one per page.
TEST_F(WriteWatchWindows, FillingAWatchedRangeTakesOneFault) {
    GuestWriteWatch whole = GuestWriteWatch::create(address(views_[0]), kSize);
    GuestWriteWatch part = GuestWriteWatch::create(address(views_[0]) + 8 * kPage, kPage);
    const uint64_t faults = guest_write_watch_stats().faults;
    std::fill_n(views_[1], 8 * kPage, uint8_t{3});
    EXPECT_EQ(guest_write_watch_stats().faults, faults + 1);
    EXPECT_EQ(whole.query(), Query::Dirty);
    EXPECT_EQ(part.query(), Query::Unchanged);   // its page is still closed
    std::fill_n(views_[0] + 8 * kPage, kSize - 8 * kPage, uint8_t{3});
    EXPECT_EQ(guest_write_watch_stats().faults, faults + 2);
    EXPECT_EQ(part.query(), Query::Dirty);
    ASSERT_TRUE(whole.rearm());
    EXPECT_EQ(whole.query(), Query::Unchanged);
    views_[1][20 * kPage] = 4;
    EXPECT_EQ(whole.query(), Query::Dirty);
}

// The pages of one watch may lie in two mappings, which one VirtualProtect call cannot span.
TEST_F(WriteWatchWindows, ARangeAcrossTwoMappingsIsWatched) {
    auto* const both =
        static_cast<uint8_t*>(VirtualAlloc(nullptr, 0x20000, MEM_RESERVE, PAGE_NOACCESS));
    ASSERT_TRUE(VirtualFree(both, 0, MEM_RELEASE));
    for (uint64_t at : {0x0, 0x10000})
        ASSERT_EQ(VirtualAlloc(both + at, 0x10000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE),
                  both + at);
    guest_write_watch_notify_direct_mapping_added(address(both), 0x20000, address(both),
                                                  kReadWrite);
    GuestWriteWatch watch = GuestWriteWatch::create(address(both), 0x20000);
    ASSERT_TRUE(static_cast<bool>(watch));
    EXPECT_EQ(watch.query(), Query::Unchanged);
    both[0x1f000] = 1;
    EXPECT_EQ(watch.query(), Query::Dirty);
    watch.reset();
    guest_write_watch_notify_direct_mapping_removed(address(both), 0x20000);
    for (uint64_t at : {0x0, 0x10000}) VirtualFree(both + at, 0, MEM_RELEASE);
}

TEST_F(WriteWatchWindows, AReadOnlyMappingStaysReadOnly) {
    GuestWriteWatch watch = GuestWriteWatch::create(address(views_[0]), kPage);
    protect(views_[0], PAGE_READONLY, kRead);
    EXPECT_NE(watch.query(), Query::Unchanged);   // its protection changed: start again
    watch.reset();
    EXPECT_EQ(protection_of(views_[0]), DWORD{PAGE_READONLY});
    EXPECT_EQ(protection_of(views_[1]), DWORD{PAGE_READWRITE});
}

// The kernel answers an error for a closed page instead of raising a fault anybody could handle.
TEST_F(WriteWatchWindows, FileReadsIntoWatchedPagesArriveAndAreSeen) {
    const std::string text(3 * kPage, 'x');
    std::ofstream(prosper_test::test_scratch_file("watched.bin"), std::ios::binary) << text;
    prosper::set_app0_root(prosper_test::test_scratch_dir().string());
    const uint64_t fd = call("open", address("/app0/watched.bin"));
    ASSERT_LT(fd, 1000u);
    struct {
        void* base;
        uint64_t bytes;
    } parts[2] = {{views_[0], kPage}, {views_[0] + 4 * kPage, kPage}};
    GuestWriteWatch watch = GuestWriteWatch::create(address(views_[0]), 8 * kPage);
    EXPECT_EQ(call("readv", fd, address(parts), 2), 2 * kPage);
    EXPECT_EQ(views_[1][5 * kPage - 1], 'x');
    EXPECT_EQ(watch.query(), Query::Dirty);
    ASSERT_TRUE(watch.rearm());
    EXPECT_EQ(call("read", fd, address(views_[0] + 6 * kPage), kPage), kPage);
    EXPECT_EQ(views_[1][7 * kPage - 1], 'x');
    EXPECT_EQ(watch.query(), Query::Dirty);
    call("close", fd);
}

TEST_F(WriteWatchWindows, AClosedPageIsStillWritableToTheGuest) {
    using prosper::gpu::guest_store_allowed;
    GuestWriteWatch watch = GuestWriteWatch::create(address(views_[0]) + kPage, kPage);
    ASSERT_EQ(protection_of(views_[0] + kPage), DWORD{PAGE_READONLY});
    // The compute fill shortcuts depend on this refusal (test_cached_compute_fill).
    EXPECT_FALSE(prosper::gpu::guest_writable(address(views_[0]) + kPage, 8));
    EXPECT_TRUE(guest_store_allowed(address(views_[0]) + kPage, 8));
    EXPECT_TRUE(guest_store_allowed(address(views_[0]), kSize));
    // sceAmprCommandBufferWriteAddress: a lost store leaves the guest waiting for good.
    const prosper::HleFn write_address = prosper::Hle::lookup("j0+3uJMxYJY");
    ASSERT_NE(write_address, nullptr);
    write_address(0, address(views_[0]) + kPage + 8, 0x1234, 0, 0, 0);
    EXPECT_EQ(*static_cast<volatile uint64_t*>(static_cast<void*>(views_[1] + kPage + 8)), 0x1234u);
    EXPECT_EQ(watch.query(), Query::Dirty);
    protect(views_[0], PAGE_READONLY, kRead);
    EXPECT_FALSE(guest_store_allowed(address(views_[0]) + kPage, 8));
}

// WriteProcessMemory would open an executable page, store and close it: a change nobody sees. The
// system call under it fails on a closed page, so guest_write_exact has to announce itself.
TEST_F(WriteWatchWindows, AProcessCopyNeverPassesTheWatchUnseen) {
    for (uint8_t* view : views_) protect(view, PAGE_EXECUTE_READWRITE, kAll);
    GuestWriteWatch watch = GuestWriteWatch::create(address(views_[0]), kPage);
    ASSERT_EQ(protection_of(views_[0]), DWORD{PAGE_EXECUTE_READ});
    const uint64_t value = 0x1234;
    EXPECT_TRUE(guest_write_exact(address(views_[0]), &value, sizeof value));
    EXPECT_EQ(*static_cast<volatile uint64_t*>(static_cast<void*>(views_[0])), value);
    EXPECT_EQ(watch.query(), Query::Dirty);
}

TEST_F(WriteWatchWindows, ThreadsStoringWhileTheWatchIsRenewedLoseNothing) {
    GuestWriteWatch watch = GuestWriteWatch::create(address(views_[0]), kSize);
    std::atomic<bool> stop{false};
    std::vector<std::thread> writers;
    writers.reserve(4);
    for (int t = 0; t < 4; ++t)
        writers.emplace_back([&, t] {
            for (uint64_t i = 0; !stop; ++i)
                *static_cast<volatile uint8_t*>(views_[t & 1] + (i % 64) * kPage + t) =
                    static_cast<uint8_t>(i);
        });
    std::vector<uint8_t> seen(kSize);
    int unchanged = 0;
    for (int round = 0; round < 300; ++round) {
        ASSERT_TRUE(watch.rearm());
        std::copy_n(views_[0], kSize, seen.begin());
        const bool same = std::equal(seen.begin(), seen.end(), views_[0]);
        if (watch.query() != Query::Unchanged) continue;
        ++unchanged;
        ASSERT_TRUE(same) << "a store went unseen in round " << round;
    }
    stop = true;
    for (auto& writer : writers) writer.join();
    RecordProperty("unchanged_rounds", unchanged);
}

// Last: it is for good. Without the helper every closed page is a crash waiting for its store.
TEST_F(WriteWatchWindows, WhenTheHelperDiesEveryPageOpens) {
    AddVectoredExceptionHandler(1, [](EXCEPTION_POINTERS* info) -> LONG {   // as exec_image_win.cpp
        const EXCEPTION_RECORD& record = *info->ExceptionRecord;
        if (record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
            !guest_write_watch_handle_fault(record.ExceptionInformation[1]))
            return EXCEPTION_CONTINUE_SEARCH;
        if (!off_stack_faults_running()) guest_write_watch_stop_closing_pages();
        return EXCEPTION_CONTINUE_EXECUTION;
    });
    GuestWriteWatch first = GuestWriteWatch::create(address(views_[0]), kPage);
    GuestWriteWatch second = GuestWriteWatch::create(address(views_[0]) + 8 * kPage, kPage);
    ASSERT_TRUE(static_cast<bool>(first) && static_cast<bool>(second));
    ASSERT_TRUE(stop_off_stack_fault_helper_for_test());
    views_[0][0] = 1;
    EXPECT_EQ(protection_of(views_[0] + 8 * kPage), DWORD{PAGE_READWRITE});
    EXPECT_EQ(second.query(), Query::Dirty);
    EXPECT_FALSE(second.rearm());
    EXPECT_FALSE(static_cast<bool>(GuestWriteWatch::create(address(views_[0]), kPage)));
    EXPECT_EQ(protection_of(views_[0]), DWORD{PAGE_READWRITE});
    // A fault that was already under way when the pages opened.
    EXPECT_TRUE(guest_write_watch_handle_fault(address(views_[0]) + 8 * kPage));
}

}   // namespace
