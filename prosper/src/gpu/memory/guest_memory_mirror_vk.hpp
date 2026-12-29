#pragma once

#include "gpu/diagnostics/vk_object_names.hpp"
#include "host/memory/direct_memory_export.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <map>
#include <mutex>
#include <span>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::gpu {

// A game maps its memory in pieces: what is one array to it can be many runs of physical memory. A
// Vulkan buffer over imported memory is one run. This gives the GPU the guest's view instead: a sparse
// buffer stands for a stretch of guest addresses, and each run is bound at the place the guest mapped
// it to. A range is bound when it is first asked for, and stays.
//
// Used by the thread that records for the device, like GuestMemoryImport, which owns this.

// The queue that binds, asked for when the device is made. A family of its own: nobody else submits to
// it, so nothing that records or presents has to wait. None where the driver has no such family.
class GuestMemoryMirrorQueue {
public:
    // Adds the queue and the features to `create`. This object outlives the vkCreateDevice call.
    void request(VkPhysicalDevice physical, VkPhysicalDeviceFeatures& features,
                 VkDeviceCreateInfo& create) {
        VkPhysicalDeviceFeatures supported{};
        vkGetPhysicalDeviceFeatures(physical, &supported);
        if (!supported.sparseBinding || !supported.sparseResidencyBuffer ||
            create.queueCreateInfoCount != 1)
            return;
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        const auto binds_only = [](const VkQueueFamilyProperties& family) {
            return family.queueCount && (family.queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) &&
                   !(family.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT));
        };
        const auto found = std::ranges::find_if(families, binds_only);
        if (found == families.end()) return;
        family_ = static_cast<uint32_t>(std::distance(families.begin(), found));
        queues_[0] = *create.pQueueCreateInfos;
        queues_[1] = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queues_[1].queueFamilyIndex = family_;
        queues_[1].queueCount = 1;
        queues_[1].pQueuePriorities = &priority_;
        create.pQueueCreateInfos = queues_.data();
        create.queueCreateInfoCount = 2;
        features.sparseBinding = VK_TRUE;
        features.sparseResidencyBuffer = VK_TRUE;
    }
    uint32_t family() const { return family_; }

private:
    uint32_t family_ = UINT32_MAX;
    float priority_ = 1.0f;
    std::array<VkDeviceQueueCreateInfo, 2> queues_{};
};

class GuestMemoryMirror {
public:
    // Where a run of guest physical memory was imported.
    struct Source {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize bytes = 0;   // how much of the run it holds
        uint32_t memory_type = 0;
    };
    struct Place {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;   // of the first run
        VkDeviceSize offset = 0;
    };

    GuestMemoryMirror() = default;
    GuestMemoryMirror(const GuestMemoryMirror&) = delete;
    GuestMemoryMirror& operator=(const GuestMemoryMirror&) = delete;

    void init(VkPhysicalDevice physical, VkDevice device, uint32_t queue_family,
              VkBufferUsageFlags usage, VkExternalMemoryHandleTypeFlagBits handle) {
        if (queue_family == UINT32_MAX) return;
        const VkPhysicalDeviceExternalBufferInfo asked{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
            .pNext = nullptr,
            .flags = kFlags,
            .usage = usage,
            .handleType = handle};
        VkExternalBufferProperties answer{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(physical, &asked, &answer);
        const auto can = answer.externalMemoryProperties.externalMemoryFeatures;
        if (!(can & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) ||
            can & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT)
            return;
        const VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(device, &fence, nullptr, &bound_) != VK_SUCCESS) return;
        vkGetDeviceQueue(device, queue_family, 0, &queue_);
        device_ = device;
        usage_ = usage;
        handle_ = handle;
    }
    bool ready() const { return device_ != VK_NULL_HANDLE; }

    // The device is done with every place.
    void destroy() {
        for (const Stretch& stretch : stretches_) vkDestroyBuffer(device_, stretch.buffer, nullptr);
        if (bound_) vkDestroyFence(device_, bound_, nullptr);
        stretches_.clear();
        bound_ = VK_NULL_HANDLE;
        device_ = VK_NULL_HANDLE;
    }

    // Guest [addr, addr+bytes), which is `runs` in order, each on whole guest pages. `source(phys,
    // bytes)` imports the start of a run. `backing` names the memory `runs` point into.
    template <typename Imported>
    Place place(uint64_t addr, uint64_t bytes, std::span<const host::DirectMemoryRun> runs,
                uint64_t backing, Imported&& source) {
        if (!ready() || runs.empty() || bytes > kStretch - kStep) return {};
        const uint64_t base = addr / kStep * kStep;
        Stretch* stretch = nullptr;
        for (Stretch& known : stretches_)
            if (known.base == base && known.backing == backing && !known.outdated) stretch = &known;
        if (stretch && std::ranges::any_of(
                           runs, [&](const auto& run) { return contradicts(*stretch, run); })) {
            // The guest mapped other memory here. The GPU may still read the old one.
            stretch->outdated = true;
            stretch = nullptr;
        }
        if (!stretch) stretch = add_stretch(base, backing);
        if (!stretch || !bind(*stretch, runs, source)) return {};
        const auto first = std::prev(stretch->bound.upper_bound(runs.front().addr));
        return {stretch->buffer, first->second.memory, addr - base};
    }

private:
    static constexpr VkBufferCreateFlags kFlags =
        VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
    // A buffer begins at every step and reaches over the next ones, so a range that crosses a step is
    // in one buffer all the same.
    static constexpr uint64_t kStep = 256ull << 20, kStretch = 4 * kStep;
    static constexpr uint64_t kGuestPage = 16384;
    static constexpr size_t kMostStretches = 512;

    struct Bound {
        uint64_t end = 0, phys = 0;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    struct Stretch {
        uint64_t base = 0, backing = 0;
        uint32_t memory_types = 0;   // what the driver lets the buffer be bound to
        bool outdated = false;
        VkBuffer buffer = VK_NULL_HANDLE;
        std::map<uint64_t, Bound> bound;   // by guest address, none within another
    };

    static bool contradicts(const Stretch& stretch, const host::DirectMemoryRun& run) {
        auto at = stretch.bound.upper_bound(run.addr);
        if (at != stretch.bound.begin()) --at;
        for (; at != stretch.bound.end() && at->first < run.addr + run.bytes; ++at)
            if (at->second.end > run.addr && at->second.phys - at->first != run.phys - run.addr)
                return true;
        return false;
    }

    Stretch* add_stretch(uint64_t base, uint64_t backing) {
        if (stretches_.size() >= kMostStretches) {
            if (!full_)
                std::fprintf(stderr,
                             "[guest-import] %zu views of guest memory in pieces: no more, "
                             "and what needs one is copied\n",
                             stretches_.size());
            full_ = true;
            return nullptr;
        }
        VkExternalMemoryBufferCreateInfo external{
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes = handle_;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
        info.flags = kFlags;
        info.size = kStretch;
        info.usage = usage_;
        Stretch made;
        made.base = base;
        made.backing = backing;
        if (vkCreateBuffer(device_, &info, nullptr, &made.buffer) != VK_SUCCESS) return nullptr;
        VkMemoryRequirements needs{};
        vkGetBufferMemoryRequirements(device_, made.buffer, &needs);
        if (kGuestPage % needs.alignment) {
            vkDestroyBuffer(device_, made.buffer, nullptr);
            return nullptr;
        }
        made.memory_types = needs.memoryTypeBits;
        vk_name_object(device_, VK_OBJECT_TYPE_BUFFER, reinterpret_cast<uint64_t>(made.buffer),
                       "prosper guest memory in pieces");
        return &stretches_.emplace_back(std::move(made));
    }

    template <typename Imported>
    bool bind(Stretch& stretch, std::span<const host::DirectMemoryRun> runs, Imported& source) {
        std::vector<VkSparseMemoryBind> binds;
        std::map<uint64_t, Bound> added;
        const auto add = [&](uint64_t at, uint64_t end, uint64_t phys) {
            while (at < end) {
                const Source found = source(phys, end - at);
                if (!found.memory || !found.bytes ||
                    !(stretch.memory_types >> found.memory_type & 1u))
                    return false;
                const uint64_t bytes = std::min<uint64_t>(found.bytes, end - at);
                binds.push_back({at - stretch.base, bytes, found.memory, found.offset, 0});
                added.emplace(at, Bound{at + bytes, phys, found.memory});
                at += bytes, phys += bytes;
            }
            return true;
        };
        for (const host::DirectMemoryRun& run : runs) {
            uint64_t at = run.addr;
            const uint64_t end = run.addr + run.bytes;
            auto known = stretch.bound.upper_bound(at);
            if (known != stretch.bound.begin()) --known;
            for (; known != stretch.bound.end() && known->first < end && at < end; ++known) {
                if (known->second.end <= at) continue;
                if (known->first > at && !add(at, known->first, run.phys + (at - run.addr)))
                    return false;
                at = std::max(at, known->second.end);
            }
            if (at < end && !add(at, end, run.phys + (at - run.addr))) return false;
        }
        if (binds.empty()) return true;
        const VkSparseBufferMemoryBindInfo buffer{
            stretch.buffer, static_cast<uint32_t>(binds.size()), binds.data()};
        VkBindSparseInfo info{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
        info.bufferBindCount = 1;
        info.pBufferBinds = &buffer;
        // The renderer and compute may each have a mirror on one device, and so on one queue.
        static std::mutex queue;
        const std::scoped_lock lock(queue);
        if (vkResetFences(device_, 1, &bound_) != VK_SUCCESS ||
            vkQueueBindSparse(queue_, 1, &info, bound_) != VK_SUCCESS ||
            vkWaitForFences(device_, 1, &bound_, VK_TRUE, UINT64_MAX) != VK_SUCCESS)
            return false;
        stretch.bound.merge(added);
        return true;
    }

    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkFence bound_ = VK_NULL_HANDLE;
    VkBufferUsageFlags usage_ = 0;
    VkExternalMemoryHandleTypeFlagBits handle_ = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    bool full_ = false;
    std::vector<Stretch> stretches_;
};

}   // namespace prosper::gpu
