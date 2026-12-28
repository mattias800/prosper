#pragma once

#include "host/memory/deferred_guest_result.hpp"
#include "shared/live/live_compute_bound_resources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>

namespace prosper::frontend {

// The mapped retile output of a dispatch, handed to the host layer until the guest or
// prosper reads it (host/memory/deferred_guest_result.hpp).
template <class Context>
struct DeferredRetileOwner {
    Context& context;
    VkBuffer buffer;
    VkDeviceMemory memory;
    ~DeferredRetileOwner() {
        // A lost submission may still be reading the buffer.
        if (!memory || context.completion_unproven) return;
        context.unmap_memory(memory);
        vkDestroyBuffer(context.device, buffer, nullptr);
        context.release_memory(memory);
    }
};

// Leave the finished guest-layout bytes in the retile buffer instead of copying them to the guest.
// Returns those bytes, or null when the caller must write back now. On success `bi` no longer owns
// the buffer, and the guest pages already count as written. `running`: the dispatch's number when the
// GPU still works on it (host/memory/gpu_completion.hpp), else 0.
template <class Context>
const uint8_t* defer_retiled_result(Context& ctx, BoundImage& bi, uint32_t running) {
    const auto* r = bi.resource;
    if (!bi.retile_buffer || bi.storage_write_mask || r->host_data || !r->gpu_addr ||
        !host::deferred_guest_results_enabled())
        return nullptr;
    void* mapped = nullptr;
    if (ctx.map_memory(bi.retile_memory, 0, bi.retile_parameters.tiled_bytes, &mapped) !=
        VK_SUCCESS)
        return nullptr;
    // The owner destroys its handles, so it must not exist unless the result is taken over.
    auto owner = std::shared_ptr<DeferredRetileOwner<Context>>(
        new DeferredRetileOwner<Context>{ctx, bi.retile_buffer, bi.retile_memory});
    bi.deferred_result = owner;
    const auto* bytes = static_cast<const uint8_t*>(mapped);
    bi.deferred_version =
        host::defer_guest_result({r->gpu_addr, bi.guest_bytes, bytes, owner,
                                  static_cast<size_t>(bi.retile_parameters.tiled_bytes),
                                  reinterpret_cast<uint64_t>(bi.retile_buffer), 0, running});
    if (bi.deferred_version) return bytes;
    // Declined: `bi` keeps the buffer, so the owner must forget it.
    owner->buffer = VK_NULL_HANDLE;
    owner->memory = VK_NULL_HANDLE;
    bi.deferred_result.reset();
    ctx.unmap_memory(bi.retile_memory);
    return nullptr;
}

}   // namespace prosper::frontend
