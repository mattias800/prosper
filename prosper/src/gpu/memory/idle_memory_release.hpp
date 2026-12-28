#pragma once
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstddef>

namespace prosper::gpu {

// The compute pool and the renderer's pool lie on one card but do not know each other. When the
// renderer finds the card full, it can ask compute to give up what lies idle there, instead of putting
// a render target in the PC's memory.
//
// The function may be called on any thread, and frees only memory of `device` that nothing uses. It
// returns how many allocations it freed.
using IdleMemoryRelease = size_t (*)(VkDevice device);

inline std::atomic<IdleMemoryRelease>& idle_compute_memory_release() {
    static std::atomic<IdleMemoryRelease> release{nullptr};
    return release;
}

inline size_t release_idle_compute_memory(VkDevice device) {
    const IdleMemoryRelease release = idle_compute_memory_release().load(std::memory_order_acquire);
    return release ? release(device) : 0;
}

}   // namespace prosper::gpu
