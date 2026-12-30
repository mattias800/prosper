// The buffers a frame allocates and frees must not fault their pages in again on the next frame.
#include "host/platform/allocator_tuning.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__GLIBC__)
#include <sys/resource.h>

namespace {

long faults_of_one_frame() {
    rusage before{}, after{};
    getrusage(RUSAGE_THREAD, &before);
    for (const size_t mib : {size_t{1}, size_t{8}, size_t{24}}) {
        const size_t bytes = mib << 20;
        void* block = std::malloc(bytes);   // NOLINT(cppcoreguidelines-no-malloc)
        std::memset(block, 1, bytes);
        asm volatile("" : : "g"(block) : "memory");   // or the compiler drops all three calls
        std::free(block);   // NOLINT(cppcoreguidelines-no-malloc)
    }
    getrusage(RUSAGE_THREAD, &after);
    return after.ru_minflt - before.ru_minflt;
}

TEST(AllocatorTuning, ASecondFrameReusesTheMemoryOfTheFirst) {
    ASSERT_TRUE(prosper::host::keep_freed_memory());
    const auto second_frame = [] {
        faults_of_one_frame();
        return faults_of_one_frame();
    };
    EXPECT_LT(second_frame(), 64);
    long worker = 0;   // a thread has a heap of its own
    std::thread([&] { worker = second_frame(); }).join();
    EXPECT_LT(worker, 64);
}

// More at once than the pad that a trim leaves behind.
TEST(AllocatorTuning, ALargeFrameIsKeptToo) {
    ASSERT_TRUE(prosper::host::keep_freed_memory());
    constexpr size_t kBytes = size_t{24} << 20;
    const auto frame = [] {
        rusage before{}, after{};
        getrusage(RUSAGE_THREAD, &before);
        std::array<void*, 8> blocks{};
        for (void*& block : blocks) {
            block = std::malloc(kBytes);   // NOLINT(cppcoreguidelines-no-malloc)
            std::memset(block, 1, kBytes);
            asm volatile("" : : "g"(block) : "memory");
        }
        for (void* block : blocks) std::free(block);   // NOLINT(cppcoreguidelines-no-malloc)
        getrusage(RUSAGE_THREAD, &after);
        return after.ru_minflt - before.ru_minflt;
    };
    frame();
    EXPECT_LT(frame(), 64);
}

}   // namespace
#endif
