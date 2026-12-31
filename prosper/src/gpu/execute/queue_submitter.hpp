// queue_submitter.hpp -- gives GPU work that nobody waits for to the queue on a thread of its own.
//
// The kernel's part of vkQueueSubmit takes about 60 us on amdgpu, and Kena submits 130 times per frame: 8 %
// of the thread that executes the game's command buffers. The order on the queue stays the order of the
// calls. Whoever else uses the queue holds a SharedQueueLock (queue_submitter_vk.hpp), which waits until everything given here
// before has been submitted.
//
// A completion number of such work may be waited for at once: the submit follows without anyone having to
// do anything for it. Its fence belongs to the thread until the submit is done, so ask fence_status() and
// wait_for_fence(). If a submit fails for good the device counts as lost, and every later call, also
// through a SharedQueueLock, returns the error.
#pragma once
#include <vulkan/vulkan.h>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <vector>

namespace prosper::gpu {

class QueueSubmitter {
public:
    struct Driver {   // this library is not linked to Vulkan
        PFN_vkQueueSubmit submit;
        PFN_vkGetFenceStatus fence_status;
        PFN_vkWaitForFences wait_for_fences;
    };
    // Never destroyed: its thread runs as long as the process.
    explicit QueueSubmitter(const Driver& driver) : driver_(driver) {}

    // The command buffers and the fence stay alive until the GPU is done, as for vkQueueSubmit.
    VkResult submit(VkQueue queue, std::span<const VkCommandBuffer> commands, VkFence fence);
    // Returns when the driver has everything that was given before this call.
    void finish();
    // What went wrong, for whoever is about to use the queue directly.
    VkResult failure();
    // vkGetFenceStatus and vkWaitForFences, for a fence that may have been given here.
    VkResult fence_status(VkDevice device, VkFence fence);
    VkResult wait_for_fence(VkDevice device, VkFence fence, uint64_t timeout_ns);

    struct Totals {
        uint64_t submits = 0, driver_ns = 0;   // on the thread
        uint64_t waits = 0, wait_ns = 0;   // in finish() and for room
    };
    Totals totals();

private:
    struct Job {
        VkQueue queue;
        std::vector<VkCommandBuffer> commands;
        VkFence fence;
    };
    static constexpr size_t kMostWaiting = 64;
    static constexpr int kMostRetries = 250;   // about 5 s: by then all earlier work is over
    void run();
    VkResult submit_now(const Job& job);
    void wait_until_done(std::unique_lock<std::mutex>& lock, uint64_t number);

    Driver driver_;
    std::mutex mutex_;
    std::condition_variable work_, progress_;
    std::deque<Job> jobs_;   // the first stays until its submit is done
    uint64_t given_ = 0, done_ = 0;
    VkResult failure_ = VK_SUCCESS;
    bool started_ = false;
    Totals totals_;
};

}   // namespace prosper::gpu
