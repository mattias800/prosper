// gpu_memory_budget_vk.hpp — the Vulkan-typed face of gpu_memory_budget.
//
// It is a separate header from `gpu_memory_budget.hpp` so that one can stay free of Vulkan types
// and be included anywhere. What reaches the driver is byte-for-byte what the call site passed. On
// the renderer's device GPU-only memory that is freed may be kept and handed out again instead
// (../memory/device_memory_recycler.hpp); it stays counted as held, because it is.
//
// USE THESE INSTEAD OF CALLING vkAllocateMemory/vkFreeMemory DIRECTLY. A site that calls the driver
// directly is invisible to the budget, and an invisible ALLOCATION under-reports while an invisible
// FREE looks like a leak that is not there -- the second is worse, because a number that drifts
// upward is exactly the evidence somebody will act on. `prosper/tools/vkmem_coverage.py` finds any
// site that has slipped past this, and a ctest case runs it.
#pragma once
#include "gpu/diagnostics/device_allocation_sites.hpp"
#include "gpu/diagnostics/gpu_memory_budget.hpp"
#include "gpu/memory/device_memory_recycler.hpp"
#include "diagnostics/env_cache.hpp"
#include "diagnostics/perf/perf_ledger.hpp"   // #3891: allocation churn beside the texture alarm

#include <algorithm>
#include <chrono>
#include <cstring>
#include <source_location>
#include <vulkan/vulkan.h>

namespace prosper::gpu {

// Record a device's heap layout from its properties. Call once per device, before allocating.
inline void set_device_heaps(const VkPhysicalDeviceMemoryProperties& props) {
    uint32_t type_heap[VK_MAX_MEMORY_TYPES] = {};
    uint64_t heap_size[VK_MAX_MEMORY_HEAPS] = {};
    const uint32_t types = props.memoryTypeCount < VK_MAX_MEMORY_TYPES
        ? props.memoryTypeCount : VK_MAX_MEMORY_TYPES;
    const uint32_t heaps = props.memoryHeapCount < VK_MAX_MEMORY_HEAPS
        ? props.memoryHeapCount : VK_MAX_MEMORY_HEAPS;
    for (uint32_t i = 0; i < types; i++) type_heap[i] = props.memoryTypes[i].heapIndex;
    for (uint32_t i = 0; i < heaps; i++) heap_size[i] = (uint64_t)props.memoryHeaps[i].size;
    set_device_heaps(type_heap, types, heap_size, heaps);
}

// Memory that exists already, so the allocation takes none.
// GCC 16.1 from -O2 on leaves out the stores to a struct that is only reachable through another one's
// pNext, and the walk then reads what was on the stack. It takes both of these to stop that: no
// inlining, and memcpy, since no VkBaseInStructure lives there. Not in a .cpp file: prosper_core is
// built without the Vulkan headers.
[[gnu::noinline]] inline bool imports_memory(const VkMemoryAllocateInfo& info) {
    VkBaseInStructure link{};
    for (const void* next = info.pNext; next; next = link.pNext) {
        std::memcpy(&link, next, sizeof link);
        if (link.sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR ||
            link.sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT)
            return true;
    }
    return false;
}

// Keeps memory that only the GPU can reach when it is freed (device_memory_recycler.hpp). For a device
// that lives as long as the process: nothing here gives the memory back before vkDestroyDevice.
inline void recycle_device_memory(VkDevice device, const VkPhysicalDeviceMemoryProperties& props) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, while the device is made
    if (PROSPER_ENV_ON("PROSPER_NO_DEVICE_MEMORY_REUSE")) return;
    uint32_t types = 0;
    uint64_t smallest_heap = UINT64_MAX;
    for (uint32_t type = 0; type < props.memoryTypeCount; ++type) {
        // Exactly this property: anything the CPU can map is cheap, and a mapping would outlive the free.
        if (props.memoryTypes[type].propertyFlags != VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) continue;
        types |= 1u << type;
        smallest_heap = std::min<uint64_t>(
            smallest_heap, props.memoryHeaps[props.memoryTypes[type].heapIndex].size);
    }
    if (!types) return;
    constexpr uint64_t kMostIdle = 2048ull << 20u;
    device_memory_recycler().enable(types, std::min(kMostIdle, smallest_heap / 16u));
    set_recycling_device(device);
}
inline bool recycles_memory_of(VkDevice device) {
    return device && recycling_device() == device;
}
inline void free_recycled(VkDevice device, const std::vector<uint64_t>& handles) {
    for (const uint64_t handle : handles) {
        note_device_free(handle);
        vkFreeMemory(device, (VkDeviceMemory)handle,
                     nullptr);   // a pointer or a number, by platform
    }
}

// The part of a heap's use that is idle here. A budget must not count it: it is there for the asking.
inline uint64_t idle_device_bytes(VkDevice device, const VkPhysicalDeviceMemoryProperties& props,
                                  uint32_t heap) {
    if (!recycles_memory_of(device)) return 0;
    uint32_t types = 0;
    for (uint32_t type = 0; type < props.memoryTypeCount; ++type)
        if (props.memoryTypes[type].heapIndex == heap) types |= 1u << type;
    return device_memory_recycler().idle_bytes(types);
}
inline uint64_t less_idle(uint64_t bytes, uint64_t idle) {
    return bytes - std::min(bytes, idle);
}
inline void free_expired_device_memory(VkDevice device) {
    if (recycles_memory_of(device)) free_recycled(device, device_memory_recycler().expired());
}

// vkAllocateMemory, counted. Only a VK_SUCCESS is counted, and `out` is whatever the driver wrote.
//
// A FAILURE reports the budget from here, which is the only place that sees every failure. It was
// once wired at a single call site instead, and that made a property of the instrument out of a
// property of one of its many sites: a renderer allocation could fail and still print no
// number, which is precisely the #3533 scenario the whole thing exists for.
//
// `where` is who asked, for the exit report `[device-memory]`; a pool passes its own caller on.
inline VkResult
allocate_device_memory(VkDevice device, const VkMemoryAllocateInfo* info, VkDeviceMemory* out,
                       const std::source_location& where = std::source_location::current()) {
    const bool imported = info && imports_memory(*info);
    // With a pNext the memory has a purpose of its own; it is neither kept nor replaced.
    const bool recycles = info && !info->pNext && recycles_memory_of(device);
    if (recycles)
        if (const auto kept = device_memory_recycler().take(info->memoryTypeIndex,
                                                            (uint64_t)info->allocationSize)) {
            *out = (VkDeviceMemory)*kept;
            note_device_memory_taken(where, *kept, (uint64_t)info->allocationSize);
            return VK_SUCCESS;
        }
    const auto has_room = [&] {
        return !info || imported ||
               device_allocation_fits(info->memoryTypeIndex, (uint64_t)info->allocationSize);
    };
    namespace perf = prosper::diagnostics::perf;
    const auto began = std::chrono::steady_clock::now();
    const auto allocate = [&] {
        const perf::CostScope timed(perf::Cost::DeviceAllocate);
        return has_room() ? vkAllocateMemory(device, info, nullptr, out)
                          : VK_ERROR_OUT_OF_DEVICE_MEMORY;
    };
    VkResult status = allocate();
    if ((status == VK_ERROR_OUT_OF_DEVICE_MEMORY || status == VK_ERROR_TOO_MANY_OBJECTS) &&
        recycles_memory_of(device))
        // Idle memory is worth less than what is needed now.
        if (const auto idle = device_memory_recycler().drain(); !idle.empty()) {
            free_recycled(device, idle);
            status = allocate();
        }
    if (status == VK_SUCCESS) {
        if (info && !imported)
            note_device_alloc_site(where, (uint64_t)*out, (uint64_t)info->allocationSize,
                                   std::chrono::steady_clock::now() - began);
        perf::add(perf::Counter::DeviceAllocations);
        if (info) perf::add(perf::Counter::DeviceAllocatedBytes, (uint64_t)info->allocationSize);
        if (recycles)
            device_memory_recycler().allocated((uint64_t)*out, info->memoryTypeIndex,
                                               (uint64_t)info->allocationSize);
        if (info)
            note_device_alloc((uint64_t)*out, info->memoryTypeIndex, (uint64_t)info->allocationSize,
                              imported);
        report_device_memory_periodically();
        return status;
    }
    report_allocation_failure(static_cast<int>(status),
                              info ? (uint64_t)info->allocationSize : 0,
                              info ? info->memoryTypeIndex : 0);
    return status;
}

// vkFreeMemory, counted. VK_NULL_HANDLE is a legal no-op for both the driver and the counter.
inline void free_device_memory(VkDevice device, VkDeviceMemory memory) {
    if (memory) note_device_memory_returned((uint64_t)memory);
    if (memory && recycles_memory_of(device)) {
        free_recycled(device, device_memory_recycler().release((uint64_t)memory));
        report_device_memory_periodically();
        return;
    }
    note_device_free((uint64_t)memory);
    report_device_memory_periodically();
    vkFreeMemory(device, memory, nullptr);
}

}  // namespace prosper::gpu
