// A guest thread or fiber with a small stack gets a roomy one for host work; others stay put.
#include "host/image/exec_image.hpp"
#include "host/platform/host_work_stack.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#endif

using prosper::host::call_on_host_work_stack;
using prosper::host::guest_stack_room;
using prosper::host::with_host_work_stack;

namespace {

uintptr_t here() {
    return reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
}

// The calling thread registered as a guest thread whose stack holds `bytes` below this frame.
class GuestThread {
public:
    explicit GuestThread(size_t bytes) : GuestThread(here() - bytes, bytes + (size_t{1} << 16)) {}
    GuestThread(uintptr_t base, size_t bytes) {
        prosper::register_thread_stack(id_, reinterpret_cast<void*>(base), bytes);
    }
    ~GuestThread() { prosper::unregister_thread_stack(id_); }
    GuestThread(const GuestThread&) = delete;
    GuestThread& operator=(const GuestThread&) = delete;

private:
    // The key each platform's thread trampoline registers under.
#ifdef _WIN32
    uint64_t id_ = GetCurrentThreadId();
#else
    uint64_t id_ = static_cast<uint64_t>(pthread_self());
#endif
};

// More than a job's whole stack, written to its far end.
int deep_work() {
    std::array<volatile uint8_t, size_t{2} << 20> frame;
    for (size_t i = 0; i < frame.size(); i += 4096) frame[i] = 1;
    return frame[4096];
}

bool same_stack(uintptr_t a, uintptr_t b) {
    return (a > b ? a - b : b - a) < (size_t{1} << 16);
}

}   // namespace

TEST(HostWorkStack, AThreadTheGuestDoesNotOwnStaysOnItsStack) {
    std::thread([] {
        EXPECT_EQ(guest_stack_room(), SIZE_MAX);
        const uintptr_t outside = here();
        EXPECT_TRUE(same_stack(with_host_work_stack([] { return here(); }), outside));
    }).join();
}

TEST(HostWorkStack, AGuestThreadWithRoomStaysOnItsStack) {
    std::thread([] {
        const GuestThread guest(size_t{2} << 20);
        const uintptr_t outside = here();
        EXPECT_TRUE(same_stack(with_host_work_stack([] { return here(); }), outside));
    }).join();
}

TEST(HostWorkStack, ASmallStackIsLeftForDeepWork) {
    std::thread([] {
        const GuestThread guest(size_t{64} << 10);
        EXPECT_LE(guest_stack_room(), size_t{64} << 10);
        const uintptr_t outside = here();
        EXPECT_FALSE(same_stack(with_host_work_stack([] { return here(); }), outside));
        EXPECT_EQ(with_host_work_stack(deep_work), 1);
        EXPECT_LE(guest_stack_room(), size_t{64} << 10) << "back where the call came from";
    }).join();
}

// A fiber runs on a stack that is not its thread's, whatever room the thread itself would have.
TEST(HostWorkStack, AFiberIsLeftForDeepWork) {
    std::thread([] {
        const GuestThread guest(uintptr_t{0x10000}, size_t{8} << 20);
        EXPECT_EQ(guest_stack_room(), 0u);
        EXPECT_EQ(with_host_work_stack(deep_work), 1);
    }).join();
}

TEST(HostWorkStack, NestedWorkStaysOnTheHostStack) {
    std::thread([] {
        const GuestThread guest(size_t{64} << 10);
        EXPECT_TRUE(with_host_work_stack([] {
            const uintptr_t outer = here();
            EXPECT_FALSE(call_on_host_work_stack([](void*) {}, nullptr));
            return same_stack(with_host_work_stack([] { return here(); }), outer);
        }));
    }).join();
}

TEST(HostWorkStack, AnExceptionArrivesAtTheCaller) {
    std::thread([] {
        const GuestThread guest(size_t{64} << 10);
        EXPECT_THROW(with_host_work_stack([]() -> int { throw std::runtime_error("work"); }),
                     std::runtime_error);
        EXPECT_FALSE(same_stack(with_host_work_stack([] { return here(); }), here()))
            << "the stack is free again";
    }).join();
}

// A collector scans a stopped thread from the reported stack pointer up to its registered base.
TEST(HostWorkStack, AThreadStoppedInsideTheWorkReportsWhereItLeftItsOwnStack) {
    std::thread([] {
        const GuestThread guest(size_t{64} << 10);
        const uint64_t outside = here();
        EXPECT_EQ(prosper::host::guest_stack_pointer(outside), outside);
        const uint64_t reported = with_host_work_stack(
            [] { return prosper::host::guest_stack_pointer(static_cast<uint64_t>(here())); });
        EXPECT_TRUE(same_stack(reported, outside));
        EXPECT_LT(reported, outside) << "below everything the caller holds";
    }).join();
}
