// Where compute result buffers live when the GPU has its own memory (#5613).
//
// On a discrete GPU every host-cached buffer is across a bus. Two of prosper's own writes are many
// small operations, which a bus carries far slower than one bulk copy of the same bytes: the
// retile shader's word stores in tiled order, and the result comparison's atomic on one changed
// word. Those two go to device memory here, and so does the previous result of a BUFFER that the
// comparison reads; a storage image's previous result is its host staging buffer and stays there.
// Unified memory keeps the single host buffer.
#pragma once
#include "gpu/execute/host_read_barrier.hpp"
#include "gpu/memory/memory_type_select.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace prosper::frontend {

// Retiles whose shader wrote device memory first; every other retile wrote the host buffer.
inline std::atomic<uint64_t>& gpu_retile_device_output_copies() {
    static std::atomic<uint64_t> count{0};
    return count;
}

// Makes every retile's device allocation fail, as on a full card.
inline std::atomic<bool>& gpu_retile_device_output_failure_for_test() {
    static std::atomic<bool> fail{false};
    return fail;
}

// A failed allocation empties the compute memory pool before it gives up, so on a full card asking
// again for every retile would cost more than the device memory saves. Ask again after a while.
struct DeviceMemoryBackoff {
    static constexpr uint32_t kSkippedRequests = 600;
    uint32_t skip = 0;
    bool allowed() {
        if (!skip) return true;
        --skip;
        return false;
    }
    void failed(const char* what) {
        skip = kSkippedRequests;
        std::fprintf(stderr, "[compute] no device memory for %s; using host memory for now\n",
                     what);
    }
};

// The memory type a host-read buffer uses: coherent, and cached when the device offers it.
inline uint32_t host_read_memory_type(const VkPhysicalDeviceMemoryProperties& props,
                                      uint32_t bits) {
    return prosper::gpu::select_memory_type(
        props, bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
}

// `discrete` is "not an integrated GPU", which includes software devices. Their only memory is
// device-local and host-visible at once, so the type check keeps them on the single buffer.
inline bool host_memory_crosses_bus(bool discrete, const VkPhysicalDeviceMemoryProperties& props,
                                    uint32_t bits) {
    const uint32_t type = host_read_memory_type(props, bits);
    return discrete && type != UINT32_MAX &&
           !prosper::gpu::memory_type_is_device_local(props, type);
}

// Memory for the two buffers only the comparison itself works on: its flags and the previous
// result. The host reads four bytes of flags and seeds a previous result once, so an uncached
// mapping of device memory costs it nothing, while the shader reads every word of the previous
// result each time.
//
// A device without resizable BAR maps only a small window of its memory, which the driver needs
// too. One buffer may take at most 1/64 of the heap. That admits the flags everywhere, and a previous
// result (8 MiB or more by default) only on a heap of at least 512 MiB.
inline uint32_t compare_memory_type(bool discrete, const VkPhysicalDeviceMemoryProperties& props,
                                    const VkMemoryRequirements& requirements) {
    const uint32_t bits = requirements.memoryTypeBits;
    const uint32_t host = host_read_memory_type(props, bits);
    if (!host_memory_crosses_bus(discrete, props, bits)) return host;
    const uint32_t device = prosper::gpu::find_memory_type(
        props, bits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (device == UINT32_MAX) return host;
    const VkDeviceSize heap = props.memoryHeaps[props.memoryTypes[device].heapIndex].size;
    return requirements.size > heap / 64 ? host : device;
}

// Mapped comparison memory, falling back to the host type when device memory is full.
template <class Context>
VkDeviceMemory allocate_compare_memory(Context& ctx, bool discrete,
                                       const VkMemoryRequirements& requirements) {
    const uint32_t host = host_read_memory_type(ctx.memory, requirements.memoryTypeBits);
    const uint32_t type = compare_memory_type(discrete, ctx.memory, requirements);
    if (type != host && ctx.device_memory_backoff.allowed()) {
        if (const VkDeviceMemory memory = ctx.allocate_memory(requirements.size, type, true))
            return memory;
        ctx.device_memory_backoff.failed("a result comparison");
    }
    return ctx.allocate_memory(requirements.size, host, true);
}

// Device memory no mapping can reach, or UINT32_MAX. Released memory is pooled by type, and an upload
// first reads what its mapped allocation held before; nothing makes this shader's writes visible to
// the host, so the two must never share a type.
inline uint32_t retile_output_memory_type(const VkPhysicalDeviceMemoryProperties& props,
                                          uint32_t bits) {
    const uint32_t type =
        prosper::gpu::find_memory_type(props, bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX ||
        (props.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0)
        return UINT32_MAX;
    return type;
}

// Optional device-memory target of one retile. Absent, the shader writes the host buffer itself.
struct RetileDeviceOutput {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;

    // Stays absent when host memory is not across a bus, or on any failure. `Context` supplies
    // `device`, `memory`, `device_memory_backoff`, `allocate_memory(bytes, type)` (null on failure)
    // and `release_memory(memory)`.
    template <class Context>
    void prepare(Context& ctx, bool discrete, uint32_t host_buffer_type_bits, VkDeviceSize bytes) {
        if (!host_memory_crosses_bus(discrete, ctx.memory, host_buffer_type_bits) ||
            !ctx.device_memory_backoff.allowed())
            return;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = bytes;
        ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(ctx.device, &ci, nullptr, &buffer) != VK_SUCCESS) {
            buffer = VK_NULL_HANDLE;
            return;
        }
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(ctx.device, buffer, &requirements);
        const uint32_t type = retile_output_memory_type(ctx.memory, requirements.memoryTypeBits);
        if (type != UINT32_MAX && !gpu_retile_device_output_failure_for_test().load())
            memory = ctx.allocate_memory(requirements.size, type);
        if (!memory || vkBindBufferMemory(ctx.device, buffer, memory, 0) != VK_SUCCESS) {
            destroy(ctx);
            ctx.device_memory_backoff.failed("a retile");
        }
    }

    // Only for work that was never submitted or has completed.
    template <class Context>
    void destroy(Context& ctx) {
        if (buffer) vkDestroyBuffer(ctx.device, buffer, nullptr);
        if (memory) ctx.release_memory(memory);
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
    }

    // Move the finished retile to the buffer the host maps. Record it inside the caller's retile
    // timestamp span, so gpu_retile_ms keeps covering the whole cost.
    void record_copy_to(VkCommandBuffer command, VkBuffer host_output, VkDeviceSize bytes) const {
        if (!buffer) return;
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(command,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
        const VkBufferCopy copy{0, 0, bytes};
        vkCmdCopyBuffer(command, buffer, host_output, 1, &copy);
        prosper::gpu::record_host_read_barrier(command, host_output);
        gpu_retile_device_output_copies().fetch_add(1, std::memory_order_relaxed);
    }
};

}   // namespace prosper::frontend
