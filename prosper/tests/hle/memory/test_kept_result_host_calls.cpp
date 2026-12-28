// Library functions that let the host kernel work on a guest buffer, while a compute result for that
// buffer still is on the GPU's side (host/memory/deferred_guest_result.hpp). The kernel cannot open
// such a page: it answers EFAULT, and the guest would see a failed read or a wake that nobody
// sent. Also: what is said when such a call was missed, and what an unmap leaves behind
// when the host refuses it.
#include "fixtures/deferred_result_mapping.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/kernel/sce_errno.hpp"

#include <gtest/gtest.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

using namespace prosper;
constexpr uint64_t kPage = 0x1000, kBytes = 64 * kPage;

uint64_t address(const void* p) {
    return reinterpret_cast<uintptr_t>(p);
}
uint64_t keep_result(uint8_t* at, uint8_t value) {
    const auto result = std::make_shared<std::vector<uint8_t>>(kBytes, value);
    return host::defer_guest_result({address(at), kBytes, result->data(), result, kBytes, 1, 0});
}
bool closed(uint8_t* at) {
    return host::hidden_guest_range_allows(address(at), 1, /*write=*/true);
}
uint64_t call(const char* name, uint64_t a0 = 0, uint64_t a1 = 0, uint64_t a2 = 0, uint64_t a3 = 0,
              uint64_t a4 = 0, uint64_t a5 = 0) {
    const HleFn fn = Hle::lookup(nid_hash(name));
    EXPECT_NE(fn, nullptr) << name;
    return fn ? fn(a0, a1, a2, a3, a4, a5) : ~0ull;
}

// An empty file that is gone after fclose.
std::FILE* temporary_file() {
#ifdef _WIN32
    char folder[MAX_PATH] = {}, name[MAX_PATH] = {};
    if (!GetTempPathA(sizeof folder, folder) || !GetTempFileNameA(folder, "kep", 0, name))
        return nullptr;
    return std::fopen(name, "w+bD");
#else
    return std::tmpfile();
#endif
}

class KeptResultHostCalls : public ::testing::Test {
protected:
    void SetUp() override {
        register_builtin_hle();
        ASSERT_TRUE(map_.ok());
        at_ = map_.view(0);
        ASSERT_NE(keep_result(at_, 'k'), 0u);
        ASSERT_TRUE(closed(at_));
    }
    test::DeferredResultMapping map_{kBytes};
    uint8_t* at_ = nullptr;
};

TEST_F(KeptResultHostCalls, FreadStoresTheFile) {
    std::vector<uint8_t> bytes(kBytes);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i * 7 + i / 255);
    FILE* file = temporary_file();
    ASSERT_NE(file, nullptr);
    ASSERT_EQ(std::fwrite(bytes.data(), 1, kBytes, file), kBytes);
    EXPECT_EQ(std::fseek(file, 0, SEEK_SET), 0);
    EXPECT_EQ(call("fread", address(at_), 1, kBytes, address(file)), kBytes);
    EXPECT_EQ(std::ferror(file), 0);
    std::fclose(file);
    EXPECT_EQ(std::memcmp(map_.view(1), bytes.data(), kBytes), 0);
}

TEST_F(KeptResultHostCalls, ARandomDeviceFillsTheBuffer) {
    const auto fd = static_cast<int>(call("sceKernelOpen", address("/dev/urandom"), 0, 0));
    ASSERT_GE(fd, 0);
    EXPECT_EQ(call("sceKernelRead", static_cast<uint64_t>(fd), address(at_), kBytes), kBytes);
    EXPECT_EQ(call("sceKernelClose", static_cast<uint64_t>(fd)), 0u);
    const std::vector<uint8_t> result(kPage, 'k');
    EXPECT_NE(std::memcmp(at_ + 40 * kPage, result.data(), kPage), 0);
}

TEST_F(KeptResultHostCalls, AWaitOnAWordInTheResultWaits) {
    const HleFn wait = Hle::lookup("Hc4CaR6JBL0");   // sceKernelWaitOnAddress, a guess at its name
    ASSERT_NE(wait, nullptr);
    uint32_t microseconds = 20'000;
    EXPECT_EQ(wait(address(at_ + 8), 0x6b6b6b6b, address(&microseconds), 0, 0, 0),
              hle::kSceKernelErrorETIMEDOUT)
        << "the word has the awaited value, so anything but a timeout is a wake nobody sent";
}

#ifdef __linux__   // on Windows the C library has no EFAULT for this
TEST_F(KeptResultHostCalls, AMissedCallIsReportedWhenTheGuestLooks) {
    FILE* file = std::tmpfile();
    ASSERT_NE(file, nullptr);
    ASSERT_EQ(ftruncate(fileno(file), kBytes), 0);
    errno = 0;
    testing::internal::CaptureStderr();
    (void)call("__error");
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
    // What a library function without a GuestBufferInKernel does.
    ASSERT_EQ(::read(fileno(file), at_, kBytes), -1);
    ASSERT_EQ(errno, EFAULT);
    testing::internal::CaptureStderr();
    const uint64_t slot = call("__error");
    const std::string said = testing::internal::GetCapturedStderr();
    std::fclose(file);
    EXPECT_NE(said.find("a host call answered EFAULT"), std::string::npos) << said;
    EXPECT_EQ(slot, address(&errno));
    EXPECT_EQ(host::deferred_guest_result_stats().refused_calls, 1u);
}
#endif

TEST_F(KeptResultHostCalls, AFileCallThatAnswersEfaultIsReported) {
    const auto fd = static_cast<int>(call("sceKernelOpen", address("/dev/urandom"), 0, 0));
    ASSERT_GE(fd, 0);
    testing::internal::CaptureStderr();
    EXPECT_EQ(static_cast<uint32_t>(call("sceKernelRead", static_cast<uint64_t>(fd), 0, 16)),
              hle::sce_error_from_host_errno(EFAULT));
    const std::string said = testing::internal::GetCapturedStderr();
    EXPECT_NE(said.find("a file call: a host call answered EFAULT"), std::string::npos) << said;
    (void)call("sceKernelClose", static_cast<uint64_t>(fd));
}

TEST_F(KeptResultHostCalls, WithoutAKeptResultEfaultIsTheGuestsOwnMistake) {
    host::bring_all_guest_results_home();
    errno = EFAULT;
    testing::internal::CaptureStderr();
    (void)call("__error");
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
}

// The guest may send one fixed map twice (GTA V does). The view stays, and its pages come back open.
TEST(KeptResultMap, TheSameFixedMapAgainShowsTheResult) {
    register_builtin_hle();
    const test::GuestFaultHandler faults;
    ASSERT_TRUE(faults.ok());
    uint64_t physical = 0, view = 0;
    ASSERT_EQ(call("sceKernelAllocateDirectMemory", 0, 0x200000000ull, kBytes, 0x10000, 0,
                   address(&physical)),
              0u);
    ASSERT_EQ(call("sceKernelMapDirectMemory", address(&view), kBytes, 3, 0, physical, 0x10000),
              0u);
    auto* const at = reinterpret_cast<uint8_t*>(view);
    std::memset(at, 'o', kBytes);
    ASSERT_NE(keep_result(at, 'n'), 0u);
    ASSERT_TRUE(closed(at));
    ASSERT_EQ(call("sceKernelMapDirectMemory", address(&view), kBytes, 3, 0x10, physical, 0x10000),
              0u);
    volatile uint8_t* const guest = at;
    EXPECT_EQ(guest[0], 'n');
    EXPECT_EQ(guest[kBytes - 1], 'n');
    guest[5 * kPage] = 'g';
    host::bring_all_guest_results_home();
    EXPECT_EQ(guest[5 * kPage], 'g') << "the result went home over a newer store";
    EXPECT_EQ(call("sceKernelMunmap", view, kBytes), 0u);
}

#ifdef __linux__
// Two views of one piece of direct memory, made by the memory library itself.
TEST(KeptResultUnmap, AViewTheHostWouldNotUnmapStaysKnown) {
#ifndef SYS_mseal
    constexpr long SYS_mseal = 462;
#endif
    register_builtin_hle();
    const test::GuestFaultHandler faults;
    ASSERT_TRUE(faults.ok());
    constexpr uint64_t kSpan = 0x40000;
    static_assert(kSpan == kBytes);
    uint64_t physical = 0, sealed = 0, other = 0;
    ASSERT_EQ(call("sceKernelAllocateDirectMemory", 0, 0x200000000ull, kSpan, 0x10000, 0,
                   address(&physical)),
              0u);
    ASSERT_EQ(call("sceKernelMapDirectMemory", address(&sealed), kSpan, 3, 0, physical, 0x10000),
              0u);
    ASSERT_EQ(call("sceKernelMapDirectMemory", address(&other), kSpan, 3, 0, physical, 0x10000),
              0u);
    if (syscall(SYS_mseal, sealed, kSpan, 0) != 0)
        GTEST_SKIP() << "this kernel cannot make an unmap fail: " << "errno " << errno;
    ASSERT_NE(call("sceKernelMunmap", sealed, kSpan), 0u) << "a sealed mapping cannot go away";

    // A sealed page cannot be closed either. So a result either reaches the backing at once, because
    // the view is known, or this view goes on showing the old bytes.
    (void)keep_result(reinterpret_cast<uint8_t*>(other), 'n');
    EXPECT_EQ(*reinterpret_cast<const volatile uint8_t*>(sealed + 9 * kPage), 'n');
    EXPECT_EQ(*reinterpret_cast<const volatile uint8_t*>(other + 9 * kPage), 'n');
    host::bring_all_guest_results_home();
}
#endif

#ifdef _WIN32
// Last: from here on nothing is kept. The pages that are closed already still have to open.
class KeptResultsWithoutHelper : public KeptResultHostCalls {};
TEST_F(KeptResultsWithoutHelper, ClosedPagesStillOpen) {
    ASSERT_TRUE(host::stop_off_stack_fault_helper_for_test());
    ASSERT_FALSE(host::deferred_guest_results_enabled());
    ASSERT_TRUE(closed(at_));
    EXPECT_TRUE(host::guest_results_may_be_hidden());
    FILE* file = temporary_file();
    ASSERT_NE(file, nullptr);
    EXPECT_EQ(call("fwrite", address(at_), 1, kBytes, address(file)), kBytes);
    std::vector<uint8_t> bytes(kBytes);
    EXPECT_EQ(std::fseek(file, 0, SEEK_SET), 0);
    EXPECT_EQ(std::fread(bytes.data(), 1, kBytes, file), kBytes);
    std::fclose(file);
    EXPECT_EQ(bytes, std::vector<uint8_t>(kBytes, 'k'));
    // A second thread that faulted while the page was still closed asks this after it has opened.
    EXPECT_TRUE(host::deferred_guest_result_fault_settled(address(at_), /*write=*/false));
}
#endif

}   // namespace
