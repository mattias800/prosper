#include "gpu/execute/queue_submitter.hpp"
#include "host/memory/gpu_completion.hpp"
#include "host/platform/gpu_submit_gate.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>

namespace prosper::gpu {
namespace {
uint64_t nanoseconds_since(std::chrono::steady_clock::time_point start) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - start)
                                     .count());
}
}   // namespace

VkResult QueueSubmitter::submit(VkQueue queue, std::span<const VkCommandBuffer> commands,
                                VkFence fence) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (failure_ != VK_SUCCESS) return failure_;
    if (!started_) {
        started_ = true;
        std::thread([this] { run(); }).detach();
    }
    if (given_ - done_ >= kMostWaiting) wait_until_done(lock, given_ - kMostWaiting + 1);
    if (failure_ != VK_SUCCESS) return failure_;
    jobs_.push_back({queue, {commands.begin(), commands.end()}, fence});
    ++given_;
    lock.unlock();
    work_.notify_one();
    return VK_SUCCESS;
}

void QueueSubmitter::finish() {
    std::unique_lock<std::mutex> lock(mutex_);
    wait_until_done(lock, given_);
}

VkResult QueueSubmitter::fence_status(VkDevice device, VkFence fence) {
    {
        const std::scoped_lock lock(mutex_);
        if (failure_ != VK_SUCCESS) return failure_;
        if (std::ranges::any_of(jobs_, [&](const Job& job) { return job.fence == fence; }))
            return VK_NOT_READY;
    }
    return driver_.fence_status(device, fence);
}

VkResult QueueSubmitter::wait_for_fence(VkDevice device, VkFence fence, uint64_t timeout_ns) {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        for (uint64_t number = done_ + 1; const Job& job : jobs_) {
            if (job.fence == fence) {
                wait_until_done(lock, number);
                break;
            }
            ++number;
        }
        if (failure_ != VK_SUCCESS) return failure_;
    }
    return driver_.wait_for_fences(device, 1, &fence, VK_TRUE, timeout_ns);
}

void QueueSubmitter::wait_until_done(std::unique_lock<std::mutex>& lock, uint64_t number) {
    if (done_ >= number) return;
    const auto start = std::chrono::steady_clock::now();
    progress_.wait(lock, [&] { return done_ >= number; });
    ++totals_.waits;
    totals_.wait_ns += nanoseconds_since(start);
}

QueueSubmitter::Totals QueueSubmitter::totals() {
    const std::scoped_lock lock(mutex_);
    return totals_;
}

VkResult QueueSubmitter::failure() {
    const std::scoped_lock lock(mutex_);
    return failure_;
}

VkResult QueueSubmitter::submit_now(const Job& job) {
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = static_cast<uint32_t>(job.commands.size());
    submit.pCommandBuffers = job.commands.data();
    for (int retry = 0;; ++retry) {
        const VkResult result = driver_.submit(job.queue, 1, &submit, job.fence);
        const bool memory =
            result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY;
        if (!memory || retry == kMostRetries) return result;
        // Whoever gave the job was told that it runs. Memory comes back as earlier work ends.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

void QueueSubmitter::run() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        work_.wait(lock, [&] { return !jobs_.empty(); });
        const Job& job = jobs_.front();   // appending to a deque leaves it where it is
        VkResult result = failure_;   // nothing goes to a queue that has lost what came before
        lock.unlock();
        const auto start = std::chrono::steady_clock::now();
        if (result == VK_SUCCESS) {
            result = submit_now(job);
            // A refusal at shutdown says nothing about earlier work, which may still be running.
            if (result != VK_SUCCESS && !gpu_submit_gate_shutting_down()) {
                host::give_up_on_gpu_completion();   // the numbers in it will never be written
                std::fprintf(
                    stderr,
                    "[submit-thread] ERROR: vkQueueSubmit failed (%d); no more GPU work is "
                    "submitted\n",
                    static_cast<int>(result));
            }
        }
        const uint64_t took = nanoseconds_since(start);
        lock.lock();
        failure_ = result;
        ++totals_.submits;
        totals_.driver_ns += took;
        ++done_;
        jobs_.pop_front();
        progress_.notify_all();
    }
}

}   // namespace prosper::gpu
