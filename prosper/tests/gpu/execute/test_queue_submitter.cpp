// The thread that gives GPU work to the queue, against a driver that a test can hold up or make fail.
#include "gpu/execute/queue_submitter.hpp"
#include "host/memory/gpu_completion.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {
using prosper::gpu::QueueSubmitter;

template <class Handle>
Handle handle(uintptr_t value) {
    return std::bit_cast<Handle>(value);
}

struct Driver {
    std::mutex held;   // a submit takes it, so a test that owns it holds the driver up
    std::atomic<VkResult> answer{VK_SUCCESS};
    std::mutex mutex;
    std::vector<uintptr_t> seen;
    std::vector<uintptr_t> taken() {
        const std::scoped_lock lock(mutex);
        return seen;
    }
};
Driver* g_driver = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL fake_submit(VkQueue, uint32_t count, const VkSubmitInfo* submits,
                                           VkFence) {
    const std::scoped_lock held(g_driver->held);
    const std::scoped_lock lock(g_driver->mutex);
    for (uint32_t i = 0; i < count; ++i)
        for (uint32_t k = 0; k < submits[i].commandBufferCount; ++k)
            g_driver->seen.push_back(std::bit_cast<uintptr_t>(submits[i].pCommandBuffers[k]));
    return g_driver->answer;
}

class QueueSubmitterTest : public ::testing::Test {
protected:
    // The thread of a submitter lives as long as the process, so neither is ever destroyed.
    Driver& driver = *(g_driver = new Driver);
    QueueSubmitter& submitter = *new QueueSubmitter(
        {.submit = fake_submit, .fence_status = nullptr, .wait_for_fences = nullptr});

    VkResult give(uintptr_t command, uintptr_t fence = 0) {
        const std::array commands{handle<VkCommandBuffer>(command)};
        return submitter.submit(handle<VkQueue>(1), commands, handle<VkFence>(fence));
    }
};

TEST_F(QueueSubmitterTest, KeepsTheOrderOfTheCalls) {
    std::vector<uintptr_t> expected;
    for (uintptr_t command = 1; command <= 500; ++command) {
        ASSERT_EQ(give(command), VK_SUCCESS);
        expected.push_back(command);
    }
    submitter.finish();
    EXPECT_EQ(driver.taken(), expected);
    EXPECT_EQ(submitter.totals().submits, 500u);
}

TEST_F(QueueSubmitterTest, FinishReturnsOnlyWhenTheDriverHasEverything) {
    std::unique_lock held(driver.held);
    ASSERT_EQ(give(1), VK_SUCCESS);   // does not wait for the driver
    ASSERT_EQ(give(2), VK_SUCCESS);
    auto finished = std::async(std::launch::async, [&] {
        submitter.finish();
        return driver.taken().size();
    });
    EXPECT_EQ(finished.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
    held.unlock();
    EXPECT_EQ(finished.get(), 2u);
}

TEST_F(QueueSubmitterTest, AFenceIsNotReadyWhileItsSubmitIsStillToCome) {
    std::unique_lock held(driver.held);
    ASSERT_EQ(give(1, 7), VK_SUCCESS);
    ASSERT_EQ(give(2, 8), VK_SUCCESS);
    // Neither may reach the driver, which has no function for it here.
    EXPECT_EQ(submitter.fence_status(VK_NULL_HANDLE, handle<VkFence>(7)), VK_NOT_READY);
    EXPECT_EQ(submitter.fence_status(VK_NULL_HANDLE, handle<VkFence>(8)), VK_NOT_READY);
    held.unlock();
    submitter.finish();   // the next test has another driver
}

// Whoever gave the work was told that it runs.
TEST_F(QueueSubmitterTest, IsPatientWhenMemoryIsShort) {
    driver.answer = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    ASSERT_EQ(give(1), VK_SUCCESS);
    while (driver.taken().size() < 2) std::this_thread::yield();   // it has asked again
    driver.answer = VK_SUCCESS;
    submitter.finish();
    EXPECT_EQ(submitter.failure(), VK_SUCCESS);
}

TEST_F(QueueSubmitterTest, AFailedSubmitStopsEverythingBehindIt) {
    const std::atomic<uint32_t> word{0};
    prosper::host::set_gpu_completion_word(&word);
    driver.answer = VK_ERROR_DEVICE_LOST;
    std::unique_lock held(driver.held);
    ASSERT_EQ(give(1, 7), VK_SUCCESS);
    ASSERT_EQ(give(2, 8), VK_SUCCESS);
    held.unlock();
    EXPECT_EQ(submitter.wait_for_fence(VK_NULL_HANDLE, handle<VkFence>(8), 1),
              VK_ERROR_DEVICE_LOST);
    EXPECT_EQ(submitter.fence_status(VK_NULL_HANDLE, handle<VkFence>(7)), VK_ERROR_DEVICE_LOST);
    EXPECT_EQ(give(3), VK_ERROR_DEVICE_LOST);
    EXPECT_EQ(submitter.failure(), VK_ERROR_DEVICE_LOST);
    EXPECT_EQ(driver.taken(), std::vector<uintptr_t>{1});
    // Nobody waits for a number that will never be written.
    EXPECT_TRUE(prosper::host::gpu_completion_reached(5));
    prosper::host::set_gpu_completion_word(nullptr);
}
}   // namespace
