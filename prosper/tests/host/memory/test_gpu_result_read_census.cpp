// The census that answers "who reads a compute result back from guest memory?" is only evidence if
// it can see a read. Each case here makes one by hand, outside the census's own accounting.
#include "host/memory/gpu_result_read_census.hpp"
#include "host/memory/guest_write_watch.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__linux__) && defined(__x86_64__)
#include <csignal>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

namespace {

using namespace prosper::host;
constexpr uint64_t kPage = 0x1000, kSize = 8 * kPage, kPhys = 0x40000000;
constexpr uint32_t kReadWrite = 3;
bool g_from_guest_code = false;   // what the emulator derives from the faulting instruction address

void on_fault(int, siginfo_t* info, void* context) {
    auto* uc = static_cast<ucontext_t*>(context);
    const uint64_t error = static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_ERR]);
    const uint64_t addr = reinterpret_cast<uint64_t>(info->si_addr);
    if (info->si_code == SEGV_PKUERR &&
        gpu_result_read_census_handle_fault(addr,
                                            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]),
                                            (error & 2) != 0, g_from_guest_code, context))
        return;
    if ((error & 2) && guest_write_watch_handle_fault(addr)) return;
    _exit(77);
}

constexpr size_t bit(GpuResultReader reader) {
    return size_t{1} << static_cast<size_t>(reader);
}

class GpuResultReadCensus : public ::testing::Test {
protected:
    void SetUp() override {
        if (!gpu_result_read_census_enable_for_test()) GTEST_SKIP() << "no memory protection keys";
        static char stack[256 * 1024];
        stack_t alternate{};
        alternate.ss_sp = stack;
        alternate.ss_size = sizeof stack;
        ASSERT_EQ(sigaltstack(&alternate, nullptr), 0);
        struct sigaction action{};
        action.sa_sigaction = on_fault;
        action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
        ASSERT_EQ(sigaction(SIGSEGV, &action, &previous_), 0);
        guest_write_watch_set_fault_onstack(true);
        fd_ = memfd_create("census", 0);
        ASSERT_EQ(ftruncate(fd_, kSize), 0);
        for (uint8_t*& view : view_) {
            view = static_cast<uint8_t*>(
                mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
            ASSERT_NE(view, MAP_FAILED);
            guest_write_watch_notify_direct_mapping_added(address(view), kSize, kPhys, kReadWrite);
        }
        // The first result of a process pays for the census's own self-test read.
        publish(view_[0], kPage, 0);
        if (self_test_faults_ < 0)
            self_test_faults_ = static_cast<int>(gpu_result_read_census_totals().host_faults);
        gpu_result_read_census_reset_for_test();
        g_from_guest_code = false;
    }
    void TearDown() override {
        if (fd_ < 0) return;
        gpu_result_read_census_reset_for_test();
        for (uint8_t* view : view_) {
            guest_write_watch_notify_direct_mapping_removed(address(view), kSize);
            munmap(view, kSize);
        }
        close(fd_);
        sigaction(SIGSEGV, &previous_, nullptr);
    }
    static uint64_t address(const uint8_t* p) { return reinterpret_cast<uint64_t>(p); }
    static void publish(uint8_t* at, uint64_t bytes, int value) {
        const GpuResultReaderScope writer(GpuResultReader::Unrecorded);
        std::memset(at, value, bytes);
        gpu_result_read_census_publish(address(at), bytes, GpuResultKind::Buffer);
    }
    static uint64_t closed(size_t mask) { return gpu_result_read_census_totals().bytes[0][mask]; }
    uint8_t load(size_t view, uint64_t offset) {
        return *const_cast<volatile uint8_t*>(view_[view] + offset);
    }

    static inline int self_test_faults_ = -1;
    int fd_ = -1;
    uint8_t* view_[2] = {};
    struct sigaction previous_{};
};

TEST_F(GpuResultReadCensus, OverwrittenWithoutAReadIsChargedToNobody) {
    publish(view_[0], 2 * kPage, 1);
    publish(view_[0], 2 * kPage, 2);
    EXPECT_EQ(closed(0), 2 * kPage);
    EXPECT_EQ(gpu_result_read_census_totals().open_bytes, 2 * kPage);
}

TEST_F(GpuResultReadCensus, GuestReadThroughAnotherAliasIsSeen) {
    publish(view_[0], 2 * kPage, 7);
    g_from_guest_code = true;
    EXPECT_EQ(load(1, kPage + 5), 7);
    publish(view_[0], 2 * kPage, 8);
    EXPECT_EQ(closed(bit(GpuResultReader::GuestCpu)), kPage);
    EXPECT_EQ(closed(0), kPage);
}

TEST_F(GpuResultReadCensus, SubmitThreadReadsDoNotHideALaterGuestRead) {
    publish(view_[0], kPage, 3);
    {
        const GpuResultReaderScope reader(GpuResultReader::Compute);
        EXPECT_EQ(load(0, 1), 3);
        EXPECT_EQ(load(0, 2), 3);   // no second fault for the same kind
        const GpuResultReaderScope nested(GpuResultReader::Graphics);
        EXPECT_EQ(load(0, 1), 3);
    }
    EXPECT_EQ(gpu_result_read_census_totals().scope_faults, 2u);
    g_from_guest_code = true;
    EXPECT_EQ(load(0, 9), 3);
    EXPECT_EQ(closed(bit(GpuResultReader::Compute) | bit(GpuResultReader::Graphics) |
                     bit(GpuResultReader::GuestCpu)),
              kPage);
}

TEST_F(GpuResultReadCensus, WorkerThreadsInheritTheScopeOfTheirSpawner) {
    publish(view_[0], kPage, 4);
    {
        const GpuResultReaderScope reader(GpuResultReader::Compute);
        std::thread([&] { EXPECT_EQ(load(0, 0), 4); }).join();
    }
    publish(view_[0], kPage, 5);
    EXPECT_EQ(closed(bit(GpuResultReader::Compute)), kPage);
}

TEST_F(GpuResultReadCensus, AccessBesideASmallResultIsNotCalledARead) {
    publish(view_[0] + 0x100, 0x40, 6);
    EXPECT_EQ(load(0, 0x800), 0);
    EXPECT_EQ(closed(bit(GpuResultReader::Neighbour)), 0x40u);
}

TEST_F(GpuResultReadCensus, TheFirstResultProvesTheCensusCanSeeARead) {
    EXPECT_EQ(self_test_faults_, 1);
}

TEST_F(GpuResultReadCensus, GuestStoreIsNotAReadAndHostWriteOpensThePage) {
    publish(view_[0], 2 * kPage, 1);
    view_[1][3] = 9;
    EXPECT_EQ(closed(bit(GpuResultReader::CpuWrite)), kPage);
    // A guest-pointer syscall would answer EFAULT on a page the thread has no key rights for.
    gpu_result_read_census_note_host_write(address(view_[0]) + kPage, kPage);
    int pipe_fd[2];
    ASSERT_EQ(pipe(pipe_fd), 0);
    ASSERT_EQ(write(pipe_fd[1], "x", 1), 1);
    EXPECT_EQ(read(pipe_fd[0], view_[0] + kPage, 1), 1);
    close(pipe_fd[0]);
    close(pipe_fd[1]);
}

TEST_F(GpuResultReadCensus, TheWriteWatchKeepsItsProtectionAndItsFaults) {
    publish(view_[0], kPage, 1);
    GuestWriteWatch watch = GuestWriteWatch::create(address(view_[0]), kPage);
    ASSERT_TRUE(static_cast<bool>(watch));
    EXPECT_EQ(load(1, 0), 1);   // opens the key; the page must stay write-protected
    EXPECT_EQ(watch.query(), GuestWriteWatchQuery::Unchanged);
    view_[1][0] = 2;
    EXPECT_EQ(watch.query(), GuestWriteWatchQuery::Dirty);
    EXPECT_EQ(load(0, 0), 2);
}

}   // namespace
#else
TEST(GpuResultReadCensus, NeedsMemoryProtectionKeys) {
    GTEST_SKIP();
}
#endif
