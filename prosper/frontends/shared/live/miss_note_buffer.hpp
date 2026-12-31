// The words in which shaders that load by address say what went wrong (GuestTableNote). They stay in one
// buffer that the CPU looks at when the next such dispatch comes, so that no dispatch is waited for only
// to learn that nothing happened.
#pragma once
#include "gpu/diagnostics/gpu_memory_budget_vk.hpp"
#include "gpu/memory/guest_memory_import_vk.hpp"
#include "gpu/memory/guest_memory_table.hpp"
#include "gpu/memory/memory_type_select.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>

namespace prosper::frontend {

class MissNoteBuffer {
public:
    static bool is_note(const prosper::gpu::ShaderResource& resource) {
        return resource.guest_table ==
               static_cast<uint32_t>(prosper::gpu::GuestTableResource::Misses) + 1u;
    }

    // The buffer to bind for `note`, whose host memory gets what earlier dispatches wrote. None when it
    // cannot be made: then the note is an output like any other.
    prosper::gpu::GuestMemoryWindow bind(VkDevice device,
                                         const VkPhysicalDeviceMemoryProperties& types,
                                         const prosper::gpu::ShaderResource& note) {
        if (note.host_data_size != kBytes || !note.host_data) return {};
        if (!attempted_) make(device, types);
        if (!words_) return {};
        // The first word is written first, but the four may arrive one by one: they are taken at the
        // second look.
        if (std::atomic_ref(words_[0]).load(std::memory_order_acquire) == 0) {
            seen_ = false;
        } else if (seen_) {
            std::memcpy(note.host_data, words_, kBytes);
            std::memset(words_, 0, kBytes);
            seen_ = false;
        } else {
            seen_ = true;
        }
        return {.buffer = buffer_, .memory = memory_};
    }

    void destroy(VkDevice device) {
        if (buffer_) vkDestroyBuffer(device, buffer_, nullptr);
        if (memory_) prosper::gpu::free_device_memory(device, memory_);
        *this = {};
    }

private:
    static constexpr VkDeviceSize kBytes = 4 * sizeof(uint32_t);

    void make(VkDevice device, const VkPhysicalDeviceMemoryProperties& types) {
        attempted_ = true;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = kBytes;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (vkCreateBuffer(device, &info, nullptr, &buffer_) != VK_SUCCESS) return;
        VkMemoryRequirements needs{};
        vkGetBufferMemoryRequirements(device, buffer_, &needs);
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate.allocationSize = needs.size;
        allocate.memoryTypeIndex = prosper::gpu::select_memory_type(
            types, needs.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        void* mapped = nullptr;
        if (allocate.memoryTypeIndex == UINT32_MAX ||
            prosper::gpu::allocate_device_memory(device, &allocate, &memory_) != VK_SUCCESS ||
            vkBindBufferMemory(device, buffer_, memory_, 0) != VK_SUCCESS ||
            vkMapMemory(device, memory_, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
            return;   // `destroy` releases what exists
        words_ = static_cast<uint32_t*>(mapped);
        std::memset(words_, 0, kBytes);
    }

    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    uint32_t* words_ = nullptr;
    bool attempted_ = false, seen_ = false;
};

}   // namespace prosper::frontend
