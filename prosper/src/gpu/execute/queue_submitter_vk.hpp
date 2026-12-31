// queue_submitter_vk.hpp -- the submitter of the one queue that everything shares, and the lock for whoever
// uses that queue directly. For code that links Vulkan; src/ itself does not.
#pragma once
#include "diagnostics/env_submit.hpp"
#include "diagnostics/exit_census.hpp"
#include "gpu/diagnostics/gpu_memory_budget.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/queue_submitter.hpp"
#include "host/platform/gpu_submit_gate.hpp"

#include <cstdint>
#include <cstdio>
#include <mutex>

namespace prosper::gpu {

inline VkResult submit_to_driver(VkQueue queue, uint32_t count, const VkSubmitInfo* submits,
                                 VkFence fence) {
    // Refused once the frontend shuts down (#3225): the process is about to end.
    VkResult result = VK_ERROR_DEVICE_LOST;
    {
        const GpuSubmitRegion gate;
        if (!gate.admitted()) return result;
        std::unique_lock<std::mutex> lock(shared_present_submit_mutex(), std::defer_lock);
        if (shared_present_active()) lock.lock();
        result = vkQueueSubmit(queue, count, submits, fence);
    }
    // After the submit and outside the gate: printing may block, and others may wait for this work.
    report_device_memory_periodically();
    return result;
}

// For the queue that the renderer and the compute backend share.
inline QueueSubmitter& queue_submitter() {
    static QueueSubmitter& submitter = [] -> QueueSubmitter& {
        diagnostics::register_census(nullptr, [] {
            const auto totals = queue_submitter().totals();
            if (!totals.submits) return false;
            std::fprintf(stderr,
                         "[submit-thread] %llu submits spent %.2f s in the driver; others waited "
                         "%llu times for the thread, %.2f s\n",
                         static_cast<unsigned long long>(totals.submits),
                         static_cast<double>(totals.driver_ns) / 1e9,
                         static_cast<unsigned long long>(totals.waits),
                         static_cast<double>(totals.wait_ns) / 1e9);
            return true;
        });
        return *new QueueSubmitter({.submit = submit_to_driver,
                                    .fence_status = vkGetFenceStatus,
                                    .wait_for_fences = vkWaitForFences});
    }();
    return submitter;
}

// PROSPER_NO_SUBMIT_THREAD=1 submits on the calling thread (the A/B switch).
inline bool submit_thread_enabled() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run
    static const bool enabled = !PROSPER_ENV_ON("PROSPER_NO_SUBMIT_THREAD");
    return enabled;
}

// Around every direct use of the shared queue, and around vkDeviceWaitIdle. `beside_present`: the
// frontend presents on the same queue from another thread.
class SharedQueueLock {
public:
    explicit SharedQueueLock(bool beside_present = shared_present_active())
        : lock_(shared_present_submit_mutex(), std::defer_lock) {
        queue_submitter().finish();
        if (beside_present) lock_.lock();
    }
    // vkQueueSubmit, unless earlier work was lost: what builds on it must not run.
    VkResult submit(VkQueue queue, uint32_t count, const VkSubmitInfo* submits,
                    VkFence fence) const {
        const VkResult lost = queue_submitter().failure();
        return lost != VK_SUCCESS ? lost : vkQueueSubmit(queue, count, submits, fence);
    }

private:
    std::unique_lock<std::mutex> lock_;
};

}   // namespace prosper::gpu
