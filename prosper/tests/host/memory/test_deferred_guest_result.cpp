// A compute result that stays with the GPU until somebody looks (deferred_guest_result.hpp). Every
// case drives real page protection and the real fault path, and reads through guest addresses the
// way guest code does.
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/gpu_completion.hpp"
#include "host/memory/guest_memory_copy.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "host/platform/hidden_pages.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__linux__) || defined(_WIN32)
#include "fixtures/deferred_result_mapping.hpp"

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/renderer_volume_publication.hpp"

#include <atomic>
#include <barrier>
#include <cerrno>
#include <cstdlib>
#include <new>
#include <string>
#include <thread>

namespace {
std::atomic<int> g_allocations_in_fault{0};
}
// A thread may fault while it holds malloc's lock, so the fault path must never allocate or free.
void* operator new(std::size_t bytes) {
    if (prosper::test::in_fault_handler) ++g_allocations_in_fault;
    if (void* at = std::malloc(bytes ? bytes : 1)) return at;
    throw std::bad_alloc();
}
void operator delete(void* at) noexcept {
    if (prosper::test::in_fault_handler) ++g_allocations_in_fault;
    std::free(at);
}
void operator delete(void* at, std::size_t) noexcept {
    operator delete(at);
}

namespace {

using namespace prosper::host;
constexpr uint64_t kPage = 0x1000, kPages = 64, kSize = kPages * kPage;
#ifdef _WIN32
constexpr bool kFaultsAreSlow = true;   // each one stops the process and wakes the fault helper
#else
constexpr bool kFaultsAreSlow = false;
#endif

class DeferredGuestResultTest : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(mapping_.ok());
        view_[0] = mapping_.view(0);
        view_[1] = mapping_.view(1);
        before_ = deferred_guest_result_stats();
    }
    void TearDown() override {
        bring_all_guest_results_home();
        deferred_guest_results_set_budget_for_test(0);
    }
    uint8_t* map() { return mapping_.map(); }
    void unmap(uint8_t* view) { mapping_.unmap(view); }
    uint8_t backing(uint64_t offset) const { return mapping_.backing(offset); }
    static uint64_t address(const uint8_t* p) { return reinterpret_cast<uint64_t>(p); }
    // What a dispatch left in its mapped buffer: byte i is value + i / page.
    static std::shared_ptr<std::vector<uint8_t>> result(uint64_t bytes, uint8_t value) {
        auto bytes_of = std::make_shared<std::vector<uint8_t>>(bytes);
        for (uint64_t i = 0; i < bytes; ++i)
            (*bytes_of)[i] = static_cast<uint8_t>(value + i / kPage);
        return bytes_of;
    }
    static bool defer(uint8_t* at, const std::shared_ptr<std::vector<uint8_t>>& source) {
        return defer_guest_result(
            {address(at), source->size(), source->data(), source, source->size(), 0xabc, 0x100});
    }
    static uint8_t load(const uint8_t* p) { return *const_cast<const volatile uint8_t*>(p); }
    uint64_t home(GuestResultReader reader) const {
        const size_t i = static_cast<size_t>(reader);
        return deferred_guest_result_stats().home_bytes[i] - before_.home_bytes[i];
    }

    static bool readable(const uint8_t* at) { return prosper::test::page_readable(at); }
    static bool writable(uint8_t* at) { return prosper::test::page_writable(at); }
    // sceKernelMprotect as the memory HLE performs it.
    static void guest_mprotect(uint8_t* at, uint64_t bytes, int protection) {
        const GuestBufferInKernel changing(at, bytes);
        ASSERT_TRUE(protect_pages(address(at), bytes, protection));
        guest_write_watch_notify_direct_mapping_protection(address(at), bytes,
                                                           static_cast<uint32_t>(protection));
    }

    prosper::test::DeferredResultMapping mapping_{kSize};
    uint8_t* view_[2] = {};
    DeferredGuestResultStats before_;
};

// #4625: the write that takes over part of a renderer volume may itself be a result nobody read yet.
TEST_F(DeferredGuestResultTest, SamplingAVolumeKeepsAPendingResult) {
    std::memset(view_[0], 0x11, kSize);
    ASSERT_TRUE(defer(view_[0] + 16 * kPage, result(16 * kPage, 0x40)));
    ASSERT_TRUE(prosper::gpu::sample_volume_pages(address(view_[0]), kSize));
    EXPECT_EQ(load(view_[0] + 16 * kPage), 0x40);
    EXPECT_EQ(load(view_[0] + 31 * kPage), 0x4f);
    EXPECT_EQ(load(view_[0]), 0x11);
}

// The samples are read through a view that has no page faults, so the fault that fetches a result
// never comes. Without a watch's answer they alone say that something took over part of the volume.
TEST_F(DeferredGuestResultTest, AVolumeLosesThePagesOfAResultNobodyRead) {
    std::memset(view_[0], 0x11, kSize);
    prosper::gpu::VolumeGuestPages pages(address(view_[0]), kSize);
    pages.volume_is_newest(true);
    mapping_.unmap_view(1);   // the watch cannot answer after that
    ASSERT_TRUE(defer(view_[0] + 16 * kPage, result(16 * kPage, 0x40)));
    const uint64_t base = address(view_[0]);
    EXPECT_EQ(
        pages.still_the_volumes({{base, kSize}}),
        (prosper::gpu::VolumeParts{{base, 16 * kPage}, {base + 32 * kPage, kSize - 32 * kPage}}));
}

TEST_F(DeferredGuestResultTest, NothingIsCopiedUntilSomebodyLooks) {
    std::memset(view_[0], 0xee, kSize);
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    EXPECT_EQ(backing(5 * kPage), 0xee);
    EXPECT_EQ(load(view_[0] + 5 * kPage), 6);
    EXPECT_EQ(backing(5 * kPage), 6);
    EXPECT_EQ(backing(40 * kPage), 0xee) << "one read must not bring the whole result home";
    EXPECT_EQ(home(GuestResultReader::GuestCpu), 16 * kPage);
}

TEST_F(DeferredGuestResultTest, EveryAliasSeesTheResult) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    EXPECT_EQ(load(view_[1] + 9 * kPage), 10);
    EXPECT_EQ(load(view_[0] + 9 * kPage), 10);
    EXPECT_EQ(load(view_[1] + 50 * kPage), 51);
}

// With many mappings their views are looked up in an index by physical address. It has to follow every
// change of the mappings, also right after one.
TEST_F(DeferredGuestResultTest, AWriteIsPendingInEveryViewAmongManyMappings) {
    constexpr uint64_t kMappings = 300, kFirst = 0x7100'0000'0000, kSecond = 0x7200'0000'0000,
                       kStep = 4 * kPage, kNumber = 5;
    constexpr int kProtRead = 1;
    static std::atomic<uint32_t> done{0};
    set_gpu_completion_word(&done);
    const auto mirror = [](uint64_t i, uint64_t moved) {
        return kSecond + ((i * 7 + moved) % kMappings) * kStep;
    };
    for (uint64_t i = 0; i < kMappings; ++i) {
        deferred_guest_results_map(kFirst + i * kStep, 2 * kPage, i * 2 * kPage, kProtRead);
        deferred_guest_results_map(mirror(i, 0), 2 * kPage, i * 2 * kPage, kProtRead);
    }
    const auto check = [&](uint64_t moved) {
        for (uint64_t i = 0; i < kMappings; ++i) {
            const uint64_t other = mirror(i, moved);
            ASSERT_TRUE(add_pending_gpu_write_in_all_views(kFirst + i * kStep, kPage, kNumber));
            ASSERT_EQ(pending_gpu_write(kFirst + i * kStep, kPage), kNumber) << i;
            ASSERT_EQ(pending_gpu_write(other, kPage), kNumber) << i;
            ASSERT_EQ(pending_gpu_write(other + kPage, kPage), 0u) << i;
            ASSERT_EQ(pending_gpu_write(mirror(i + 1, moved), 2 * kPage), 0u) << i;
            drop_pending_gpu_writes(kNumber);
        }
    };
    check(0);
    for (uint64_t i = 0; i < kMappings; ++i) deferred_guest_results_unmap(mirror(i, 0), 2 * kPage);
    for (uint64_t i = 0; i < kMappings; ++i)
        deferred_guest_results_map(mirror(i, 3), 2 * kPage, i * 2 * kPage, kProtRead);
    check(3);
    // One more view of a page whose views are already indexed.
    deferred_guest_results_map(kSecond - kStep, kPage, uint64_t{10} * kPage, kProtRead);
    ASSERT_TRUE(add_pending_gpu_write_in_all_views(kFirst + 5 * kStep, kPage, kNumber));
    EXPECT_EQ(pending_gpu_write(kSecond - kStep, kPage), kNumber);
    drop_pending_gpu_writes(kNumber);
    deferred_guest_results_unmap(kSecond - kStep, kPage);
    // A view that starts far below the page and reaches past it.
    constexpr uint64_t kLong = 0x7300'0000'0000;
    deferred_guest_results_map(kLong, 2 * kMappings * kPage, 0, kProtRead);
    for (uint64_t i = 0; i < kMappings; ++i) {
        ASSERT_TRUE(add_pending_gpu_write_in_all_views(kFirst + i * kStep, kPage, kNumber));
        ASSERT_EQ(pending_gpu_write(kLong + i * 2 * kPage, kPage), kNumber) << i;
        ASSERT_EQ(pending_gpu_write(mirror(i, 3), kPage), kNumber) << i;
        drop_pending_gpu_writes(kNumber);
    }
    deferred_guest_results_unmap(kLong, 2 * kMappings * kPage);
    for (uint64_t i = 0; i < kMappings; ++i) {
        deferred_guest_results_unmap(kFirst + i * kStep, 2 * kPage);
        deferred_guest_results_unmap(mirror(i, 3), 2 * kPage);
    }
    set_gpu_completion_word(nullptr);
}

TEST_F(DeferredGuestResultTest, AnOverwrittenResultIsNeverCopied) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    ASSERT_TRUE(defer(view_[0], result(kSize, 100)));
    EXPECT_EQ(deferred_guest_result_stats().unread_bytes - before_.unread_bytes, kSize);
    for (uint64_t page = 0; page < kPages; ++page)
        ASSERT_EQ(load(view_[1] + page * kPage), static_cast<uint8_t>(100 + page));
}

TEST_F(DeferredGuestResultTest, AStoreKeepsTheRestOfItsPage) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    view_[1][3 * kPage + 7] = 0x55;
    EXPECT_EQ(load(view_[0] + 3 * kPage + 7), 0x55);
    EXPECT_EQ(load(view_[0] + 3 * kPage + 8), 4);
}

TEST_F(DeferredGuestResultTest, BytesBesideAnUnalignedResultAreNotTouched) {
    std::memset(view_[0], 0xee, kSize);
    const auto source = result(20 * kPage + 0x20, 1);
    ASSERT_TRUE(defer(view_[0] + kPage + 0x10, source));
    EXPECT_EQ(load(view_[0] + kPage + 0xf), 0xee);
    EXPECT_EQ(std::memcmp(view_[0] + kPage + 0x10, source->data(), source->size()), 0);
    EXPECT_EQ(load(view_[0] + kPage + 0x10 + source->size()), 0xee);
}

TEST_F(DeferredGuestResultTest, APartlyOverlappingResultKeepsBothSides) {
    ASSERT_TRUE(defer(view_[0], result(40 * kPage, 1)));
    ASSERT_TRUE(defer(view_[0] + 20 * kPage + 0x80, result(40 * kPage, 100)));
    EXPECT_EQ(load(view_[0] + 19 * kPage), 20);
    EXPECT_EQ(load(view_[0] + 20 * kPage + 0x7f), 21);
    EXPECT_EQ(load(view_[0] + 20 * kPage + 0x80), 100);
    EXPECT_EQ(load(view_[0] + 30 * kPage), 109);
}

TEST_F(DeferredGuestResultTest, AResultWrittenAtOnceReplacesADeferredOne) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    drop_deferred_guest_bytes(address(view_[0]), 32 * kPage);
    std::memset(view_[0], 0x77, 32 * kPage);
    EXPECT_EQ(load(view_[1] + 31 * kPage), 0x77);
    EXPECT_EQ(load(view_[1] + 32 * kPage), 33);
    EXPECT_EQ(home(GuestResultReader::HostCall), 0u);
}

TEST_F(DeferredGuestResultTest, AnAnnouncedOverwriteCopiesNothingHome) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    guest_write_watch_notify_host_overwrite(address(view_[0]), 32 * kPage);
    std::memset(view_[0], 0x77, 32 * kPage);
    EXPECT_EQ(home(GuestResultReader::HostWrite), 0u);
    guest_write_watch_notify_host_write(address(view_[0]) + 32 * kPage, 32 * kPage);
    EXPECT_EQ(home(GuestResultReader::HostWrite), 32 * kPage);
    EXPECT_EQ(load(view_[1] + 31 * kPage), 0x77);
    EXPECT_EQ(load(view_[1] + 32 * kPage), 33);
}

TEST_F(DeferredGuestResultTest, BytesReplacedBehindTheViewsKeepTheirNeighbours) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    const uint64_t begin = 2 * kPage + 0x80, bytes = 6 * kPage;   // neither end on a page border
    drop_deferred_guest_physical(prosper::test::DeferredResultMapping::kPhys + begin, bytes);
    ASSERT_TRUE(mapping_.overwrite_backing(begin, bytes, 0x99));
    EXPECT_EQ(load(view_[0] + begin - 1), 3);
    EXPECT_EQ(load(view_[0] + begin), 0x99);
    EXPECT_EQ(load(view_[1] + begin + bytes - 1), 0x99);
    EXPECT_EQ(load(view_[1] + begin + bytes), 9);
}

TEST_F(DeferredGuestResultTest, TheConsumerFindsTheLiveCopyAndLosesItWhenTheCpuWrites) {
    const auto source = result(kSize - 0x800, 1);
    ASSERT_TRUE(defer(view_[0] + 0x400, source));
    GuestResultView whole, part, other_alias;
    ASSERT_TRUE(find_deferred_guest_result(address(view_[0]) + 0x400, source->size(), whole));
    EXPECT_EQ(whole.bytes, source->data());
    EXPECT_EQ(whole.gpu_handle, 0xabcu);
    ASSERT_TRUE(find_deferred_guest_result(address(view_[0]) + 8 * kPage, 4 * kPage, part));
    EXPECT_EQ(part.bytes, source->data() + 8 * kPage - 0x400);
    EXPECT_EQ(part.gpu_offset, 0x100 + 8 * kPage - 0x400);
    EXPECT_EQ(part.version, whole.version);
    ASSERT_TRUE(find_deferred_guest_result(address(view_[1]) + 0x400, source->size(), other_alias));
    EXPECT_EQ(other_alias.version, whole.version);
    GuestResultView none;
    EXPECT_FALSE(find_deferred_guest_result(address(view_[0]), source->size(), none))
        << "bytes before the result are not part of it";
    view_[0][0x500] = 0xcc;   // the open first page, so no fault announces it
    EXPECT_FALSE(find_deferred_guest_result(address(view_[0]) + 0x400, source->size(), none));
    EXPECT_TRUE(find_deferred_guest_result(address(view_[0]) + 8 * kPage, 4 * kPage, none));
    view_[0][9 * kPage] = 0xcc;
    EXPECT_FALSE(find_deferred_guest_result(address(view_[0]) + 8 * kPage, 4 * kPage, none));
}

TEST_F(DeferredGuestResultTest, SystemCallsGetTheBytesThroughTheGuardedCopy) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    uint8_t value = 0;
    EXPECT_FALSE(readable(view_[0] + kPage)) << "the hazard this guards against";
    EXPECT_TRUE(guest_read_exact(address(view_[0]) + 2 * kPage, &value, 1));
    EXPECT_EQ(value, 3);
    EXPECT_FALSE(readable(view_[0] + 4 * kPage));
    guest_write_watch_notify_host_write(address(view_[0]) + 4 * kPage, kPage);
    EXPECT_TRUE(readable(view_[0] + 4 * kPage));
    EXPECT_TRUE(writable(view_[0] + 4 * kPage));
    EXPECT_EQ(load(view_[0] + 4 * kPage + 1), 5);
}

TEST_F(DeferredGuestResultTest, AResultThatArrivesDuringASystemCallIsNotHidden) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    {
        const GuestBufferInKernel busy(view_[1] + 3 * kPage + 5, kPage);   // the other alias
        EXPECT_EQ(backing(3 * kPage), 4);
        EXPECT_FALSE(defer(view_[0], result(kSize, 100)));
        EXPECT_TRUE(defer(view_[0] + 32 * kPage, result(32 * kPage, 50))) << "no overlap";
    }
    EXPECT_TRUE(defer(view_[0], result(kSize, 100)));
    EXPECT_EQ(load(view_[0] + 3 * kPage), 103);
}

TEST_F(DeferredGuestResultTest, APermissionQuerySeesTheGuestsProtection) {
    EXPECT_FALSE(hidden_guest_range_allows(address(view_[0]), kSize, false)) << "nothing is hidden";
    ASSERT_TRUE(defer(view_[0], result(20 * kPage, 1)));
    EXPECT_TRUE(hidden_guest_range_allows(address(view_[0]), kSize, true));
    EXPECT_FALSE(hidden_guest_range_allows(address(view_[0]), kSize + kPage, false));
}

TEST_F(DeferredGuestResultTest, TheWriteWatchSeesTheResultAndLaterStores) {
    std::memset(view_[0], 0, kSize);
    GuestWriteWatch watch = GuestWriteWatch::create(address(view_[0]), kSize);
    ASSERT_TRUE(static_cast<bool>(watch));
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    EXPECT_EQ(watch.query(), GuestWriteWatchQuery::Dirty);
    ASSERT_TRUE(watch.rearm());   // armed while hidden
    EXPECT_EQ(load(view_[0] + kPage), 2);
    EXPECT_EQ(watch.query(), GuestWriteWatchQuery::Unchanged) << "a read is not a write";
    view_[1][kPage] = 9;
    EXPECT_EQ(watch.query(), GuestWriteWatchQuery::Dirty);
}

TEST_F(DeferredGuestResultTest, AMappingMadeLaterShowsTheResult) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    uint8_t* late = map();
    EXPECT_EQ(load(late + 7 * kPage), 8);
    unmap(late);
}

TEST_F(DeferredGuestResultTest, UnmappingOneAliasKeepsTheOthersRight) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    // Only the first half goes; the second half of the same mapping still names hidden pages.
    guest_write_watch_notify_direct_mapping_removed(address(view_[0]), kSize / 2);
    prosper::test::DeferredResultMapping::unmap_start(view_[0], kSize / 2);
    EXPECT_EQ(load(view_[0] + 40 * kPage), 41);
    EXPECT_EQ(load(view_[1] + 3 * kPage), 4);
    ASSERT_TRUE(defer(view_[1], result(kSize, 100)));
    EXPECT_EQ(load(view_[0] + 40 * kPage), 140);
}

TEST_F(DeferredGuestResultTest, AnUnmapTheHostRefusesLeavesTheBytesReadable) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    // The announcement comes first; here no munmap follows it.
    guest_write_watch_notify_direct_mapping_removed(address(view_[0]), kSize);
    for (uint64_t page = 0; page < kPages; ++page)
        ASSERT_EQ(load(view_[0] + page * kPage), static_cast<uint8_t>(1 + page));
    ASSERT_TRUE(defer(view_[1], result(kSize, 100)));
    EXPECT_TRUE(readable(view_[0])) << "an address that is no view any more must be left alone";
}

TEST_F(DeferredGuestResultTest, ARemapOverAHiddenRangeShowsTheNewMemory) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    // Mapped over the view, no unmap announced: its second half now shows other memory.
    uint8_t* const half = view_[0] + kSize / 2;
    ASSERT_TRUE(prosper::test::DeferredResultMapping::replace(half, kSize / 2));
    deferred_guest_results_unmap(address(half), kSize / 2);
    guest_write_watch_notify_direct_mapping_removed(address(half), kSize / 2);
    EXPECT_EQ(load(half + 3 * kPage), 0);
    half[3 * kPage] = 0x44;
    EXPECT_EQ(load(view_[1] + kSize / 2 + 3 * kPage), 36)
        << "the result still belongs to the other view";
    ASSERT_TRUE(defer(view_[1], result(kSize, 100)));
    EXPECT_EQ(load(half + 3 * kPage), 0x44);
    EXPECT_EQ(load(view_[0] + kPage), 101);
}

TEST_F(DeferredGuestResultTest, AGuestProtectionChangeOnAHiddenRangeHolds) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    guest_mprotect(view_[0], kSize / 2, kPageRead);
    EXPECT_EQ(load(view_[0] + kPage), 2);
    ASSERT_TRUE(defer(view_[1], result(kSize, 100)));   // hidden again, through the other view
    EXPECT_TRUE(hidden_guest_range_allows(address(view_[0]), kSize / 2, false));
    EXPECT_FALSE(hidden_guest_range_allows(address(view_[0]), kSize / 2, true));
    EXPECT_EQ(load(view_[0] + kPage), 101);
    EXPECT_FALSE(writable(view_[0] + kPage))
        << "opening the page gave back a right the guest removed";
    EXPECT_TRUE(writable(view_[1] + kPage));
    EXPECT_TRUE(writable(view_[0] + kSize / 2));
    guest_mprotect(view_[0], kSize / 2, 0);
    ASSERT_TRUE(defer(view_[1], result(kSize, 50)));
    EXPECT_EQ(load(view_[1] + kPage), 51);
    EXPECT_FALSE(readable(view_[0] + kPage));
}

TEST_F(DeferredGuestResultTest, AnOpenedPageComesBackAsTheWriteWatchWantsIt) {
    GuestWriteWatch watch = GuestWriteWatch::create(address(view_[0]), kSize);
    ASSERT_TRUE(static_cast<bool>(watch));
    ASSERT_FALSE(writable(view_[0])) << "the watch holds its pages read-only";
    // Armed before the page is hidden, and again while it is.
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    EXPECT_FALSE(writable(view_[0])) << "the watch would miss the guest's next store";
    ASSERT_TRUE(watch.rearm());
    EXPECT_FALSE(readable(view_[0] + 40 * kPage)) << "arming must not open a hidden page";
    EXPECT_FALSE(writable(view_[0] + 40 * kPage));
    EXPECT_FALSE(writable(view_[1] + 40 * kPage));
    EXPECT_EQ(watch.query(), GuestWriteWatchQuery::Unchanged);
    // Hidden while armed, then the watch lets go: the page comes back writable.
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    ASSERT_TRUE(watch.rearm());
    watch = {};
    EXPECT_FALSE(readable(view_[0] + 20 * kPage));
    EXPECT_TRUE(writable(view_[0] + 20 * kPage));
}

TEST_F(DeferredGuestResultTest, AFaultNeedsNoLockItsThreadMayHold) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    std::vector<uint8_t> elsewhere(kPage);
    const GuestWriteWatchPublication watch_lock_held(address(elsewhere.data()), 1);
    ASSERT_TRUE(static_cast<bool>(watch_lock_held));
    g_allocations_in_fault = 0;
    EXPECT_EQ(load(view_[0] + 5 * kPage), 6);   // would wait for itself forever
    for (uint64_t page = 0; page < kPages; ++page) (void)load(view_[0] + page * kPage);
    EXPECT_EQ(g_allocations_in_fault.load(), 0);
}

TEST_F(DeferredGuestResultTest, HidingAsksTheKernelOncePerView) {
    const auto calls = [] { return deferred_guest_result_stats().protect_calls; };
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    const uint64_t first = calls() - before_.protect_calls;
    EXPECT_GE(first, 1u);
    EXPECT_LE(first, 2u);
    ASSERT_TRUE(defer(view_[0], result(kSize, 2)));
    EXPECT_EQ(calls() - before_.protect_calls, first) << "already hidden";
}

TEST_F(DeferredGuestResultTest, ARangeThatIsOnlyPartlyOneResultIsCounted) {
    ASSERT_TRUE(defer(view_[0], result(20 * kPage, 1)));
    ASSERT_TRUE(defer(view_[0] + 20 * kPage, result(20 * kPage, 1)));
    GuestResultView view;
    EXPECT_FALSE(find_deferred_guest_result(address(view_[0]) + 10 * kPage, 20 * kPage, view));
    EXPECT_FALSE(find_deferred_guest_result(address(view_[0]) + 45 * kPage, 4 * kPage, view));
    EXPECT_EQ(deferred_guest_result_stats().split_lookups - before_.split_lookups, 1u)
        << "a range without any result is not a split one";
}

TEST_F(DeferredGuestResultTest, TheBudgetSendsTheOldestHome) {
    deferred_guest_results_set_budget_for_test(40 * kPage);
    auto first = result(20 * kPage, 1);
    const std::weak_ptr<std::vector<uint8_t>> held = first;
    ASSERT_TRUE(defer(view_[0], first));
    first.reset();
    ASSERT_TRUE(defer(view_[0] + 20 * kPage, result(20 * kPage, 50)));
    EXPECT_EQ(home(GuestResultReader::Budget), 0u);
    ASSERT_TRUE(defer(view_[0] + 40 * kPage, result(20 * kPage, 100)));
    EXPECT_EQ(home(GuestResultReader::Budget), 20 * kPage);
    EXPECT_EQ(backing(0), 1);
    EXPECT_FALSE(held.expired()) << "a fault may finish a result, so nothing is freed on the spot";
    release_finished_guest_results();
    EXPECT_TRUE(held.expired());
}

TEST_F(DeferredGuestResultTest, SmallAndUnmappedRangesAreLeftToTheCaller) {
    EXPECT_FALSE(defer(view_[0], result(8 * kPage, 1)));
    std::vector<uint8_t> elsewhere(kSize);
    EXPECT_FALSE(defer(elsewhere.data(), result(kSize, 1)));
    EXPECT_EQ(load(view_[0]), backing(0));
}

TEST_F(DeferredGuestResultTest, ManyThreadsReadingAtOnceAllSeeTheResult) {
    for (int round = 0; round < 200; ++round) {
        const auto value = static_cast<uint8_t>(round);
        ASSERT_TRUE(defer(view_[0], result(kSize, value)));
        std::atomic<int> wrong{0};
        std::vector<std::thread> readers;
        readers.reserve(4);
        for (int t = 0; t < 4; ++t)
            readers.emplace_back([&, t] {
                for (uint64_t page = 0; page < kPages; ++page)
                    if (load(view_[t & 1] + page * kPage) != static_cast<uint8_t>(value + page))
                        ++wrong;
            });
        for (std::thread& reader : readers) reader.join();
        ASSERT_EQ(wrong.load(), 0) << "round " << round;
    }
}

// The same threads for many results, as a game's workers are: each loses the race for the page
// often, and none of those faults says that the page will stay closed.
TEST_F(DeferredGuestResultTest, ThreadsThatReadOneAddressAfterEveryResultSurvive) {
    constexpr int kReaders = 4, kRounds = kFaultsAreSlow ? 2000 : 20000;
    std::barrier turn(kReaders + 1);
    std::atomic<int> wrong{0};
    std::vector<std::thread> readers;
    readers.reserve(kReaders);
    for (int t = 0; t < kReaders; ++t)
        readers.emplace_back([&] {
            for (int round = 0; round < kRounds; ++round) {
                turn.arrive_and_wait();
                if (load(view_[0]) != static_cast<uint8_t>(round)) ++wrong;
                turn.arrive_and_wait();
            }
        });
    int deferred = 0;
    for (int round = 0; round < kRounds; ++round) {
        deferred += defer(view_[0], result(kSize, static_cast<uint8_t>(round)));
        turn.arrive_and_wait();
        turn.arrive_and_wait();
    }
    for (std::thread& reader : readers) reader.join();
    EXPECT_EQ(deferred, kRounds);
    EXPECT_EQ(wrong.load(), 0);
}

// "May the guest touch this?" is two questions, to the operating system and to the kept results.
TEST_F(DeferredGuestResultTest, APermissionQuerySurvivesPagesThatOpenAndClose) {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> asked{0}, unreadable{0}, unwritable{0};
    std::thread query([&] {
        while (!stop) {
            ++asked;
            if (!prosper::gpu::guest_readable(address(view_[0]), 8)) ++unreadable;
            if (!prosper::gpu::guest_writable(address(view_[0]), 8)) ++unwritable;
        }
    });
    std::thread reader([&] {
        while (!stop) (void)load(view_[0]);
    });
    // One read opens the whole result, so between two of them nothing at all is hidden.
    const auto source = result(16 * kPage, 1);
    for (int round = 0; round < (kFaultsAreSlow ? 5000 : 50000); ++round)
        EXPECT_TRUE(defer(view_[0], source));
    stop = true;
    query.join();
    reader.join();
    EXPECT_GT(asked.load(), 1000u);
    EXPECT_EQ(unreadable.load(), 0u) << "of " << asked.load();
    EXPECT_EQ(unwritable.load(), 0u) << "of " << asked.load();
}

TEST_F(DeferredGuestResultTest, BytesTheBackingRefusesAreReportedAtOnce) {
    ASSERT_TRUE(defer(view_[0], result(kSize, 1)));
    if (!mapping_.refuse_backing_writes()) GTEST_SKIP() << "no write seal on this kernel";
    testing::internal::CaptureStderr();
    EXPECT_EQ(load(view_[0]), 0);
    const std::string said = testing::internal::GetCapturedStderr();
    EXPECT_NE(said.find("refused a compute result"), std::string::npos) << said;
    EXPECT_GT(deferred_guest_result_stats().refused_writes, before_.refused_writes);
}

TEST_F(DeferredGuestResultTest, LosingTheBackingLeavesTheOwnersToTheirThread) {
    auto source = result(kSize, 1);
    const std::weak_ptr<std::vector<uint8_t>> held = source;
    ASSERT_TRUE(defer(view_[0], source));
    source.reset();
    deferred_guest_results_set_backing(kNoBacking,
                                       0);   // a guest thread's mapping call may do this
    EXPECT_EQ(load(view_[0] + 7 * kPage), 8);
    EXPECT_FALSE(held.expired()) << "the owner is a Vulkan buffer";
    release_finished_guest_results();
    EXPECT_TRUE(held.expired());
}

}   // namespace
#else
// No page guard on this host: the interface must decline, and everything else must be harmless.
TEST(DeferredGuestResultTest, DeclinesSoTheCallerWritesBackAtOnce) {
    using namespace prosper::host;
    auto bytes = std::make_shared<std::vector<uint8_t>>(1u << 20);
    EXPECT_FALSE(deferred_guest_results_enabled());
    EXPECT_FALSE(defer_guest_result({reinterpret_cast<uint64_t>(bytes->data()), bytes->size(),
                                     bytes->data(), bytes, bytes->size(), 0, 0}));
    GuestResultView view;
    EXPECT_FALSE(find_deferred_guest_result(reinterpret_cast<uint64_t>(bytes->data()), 64, view));
    bring_guest_bytes_home(reinterpret_cast<uint64_t>(bytes->data()), 64,
                           GuestResultReader::HostCall);
    bring_all_guest_results_home();
}
#endif
