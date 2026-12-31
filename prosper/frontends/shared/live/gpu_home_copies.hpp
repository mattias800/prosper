// gpu_home_copies.hpp -- a dispatch or a batch of draws that works on guest memory itself may need the
// bytes of earlier results that are kept outside it (host/memory/deferred_guest_result.hpp). The GPU
// copies them there right before it, so that the CPU neither waits for them nor copies. Only for work
// with a completion number, its own or one for the copies alone; ahead of any other the CPU brings them
// home. "The dispatch" below is either.
#pragma once
#include "gpu/memory/guest_memory_import_vk.hpp"
#include "host/memory/deferred_guest_result.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace prosper::frontend {

class GuestPagesNeeded {
public:
    explicit GuestPagesNeeded(host::GuestResultReader reader = host::GuestResultReader::Compute)
        : reader_(reader) {}
    // Forgets the previous dispatch. Without `on_gpu` everything is brought home at once.
    void begin(bool on_gpu) {
        ranges_.clear();
        planned_.clear();
        all_memory_ = nullptr;
        on_gpu_ = on_gpu;
    }
    // The dispatch reads or writes guest [addr, addr+bytes) in place.
    void add(gpu::GuestMemoryImport& memory, uint64_t addr, uint64_t bytes, bool written) {
        if (!host::guest_results_may_be_hidden()) return;
        constexpr uint64_t kPage = 4096;
        const uint64_t begin = addr & ~(kPage - 1), end = (addr + bytes + kPage - 1) & ~(kPage - 1);
        gpu::GuestMemoryWindow window;
        const uint64_t serial = host::guest_view_serial();   // before the lookup it covers
        if (on_gpu_) window = memory.copy_window(begin, end - begin);
        if (window)
            ranges_.push_back({begin, end - begin, written, window, serial});
        else
            host::bring_guest_bytes_home(addr, bytes, reader_);
    }
    // The dispatch may read any of guest memory.
    void add_all(gpu::GuestMemoryImport& memory) {
        if (on_gpu_)
            all_memory_ = &memory;
        else
            host::bring_all_guest_results_home();
    }
    void bring_home_by_cpu() {
        if (std::exchange(all_memory_, nullptr)) host::bring_all_guest_results_home();
        for (const Range& range : ranges_)
            host::bring_guest_bytes_home(range.addr, range.bytes, reader_);
        ranges_.clear();
    }
    bool empty() const { return ranges_.empty() && !all_memory_; }
    // Records the copies into `command`, which has to be submitted at once: whoever touches the pages
    // from now on waits for a number (gpu_completion.hpp). It is the dispatch's own `number`, or
    // the one that `number(command)` records behind the copies. False: the CPU did it, or the command
    // buffer failed, or no copy was needed; there is nothing to submit. `owners` lives until the GPU
    // is done.
    bool record(VkCommandBuffer command, uint32_t number,
                std::vector<std::shared_ptr<void>>& owners) {
        return record(command, [number](VkCommandBuffer) { return number; }, owners);
    }
    template <class Number>
    bool record(VkCommandBuffer command, Number&& number,
                std::vector<std::shared_ptr<void>>& owners) {
        std::vector<host::GuestPagesInPlace> pages;
        pages.reserve(ranges_.size());
        for (const Range& range : ranges_)
            pages.push_back({range.addr, range.bytes, range.written});
        planned_.clear();
        // A range that was mapped anew since is somewhere else now.
        const uint64_t serial = host::guest_view_serial();
        const bool mapped_as_before = std::ranges::all_of(
            ranges_, [&](const Range& range) { return range.serial == serial; });
        if (mapped_as_before && record_plan(command)) {
            if (planned_.empty() && ranges_.empty()) {
                all_memory_ = nullptr;
                return false;
            }
            const uint32_t promised = number(command);
            const bool ended = vkEndCommandBuffer(command) == VK_SUCCESS;
            const size_t before = owners.size();
            for (const host::GuestResultHomeCopy& copy : planned_) owners.push_back(copy.owner);
            // Last, and nothing that may take another thread's lock follows before the submit.
            // False: a guest thread read a page since, which brought it home.
            if (ended && host::promise_guest_results_home(pages, planned_, promised)) {
                ranges_.clear();
                all_memory_ = nullptr;
                return true;
            }
            owners.resize(before);
        }
        planned_.clear();
        bring_home_by_cpu();
        return false;
    }
    // Right after the submit. If it failed, everything submitted earlier must be complete.
    void submitted(bool succeeded) {
        if (!succeeded) host::put_guest_results_home(planned_);
        planned_.clear();   // not kept: the results may not outlive the device
    }

private:
    bool record_plan(VkCommandBuffer command) {
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(command, &begin) != VK_SUCCESS) return false;
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
        for (const Range& range : ranges_) {
            std::array<host::GuestResultHomeCopy, 64> copies;
            const uint32_t count =
                host::plan_guest_results_home({range.addr, range.bytes, range.written}, copies);
            for (host::GuestResultHomeCopy& copy : std::span(copies).first(count)) {
                const uint64_t begin_of_copy = copy.addr - range.addr;
                gpu::for_window_runs(
                    range.window, begin_of_copy, copy.bytes,
                    [&](VkBuffer buffer, VkDeviceSize offset, VkDeviceSize at, VkDeviceSize bytes) {
                        const VkBufferCopy region{copy.gpu_offset + (at - begin_of_copy), offset,
                                                  bytes};
                        vkCmdCopyBuffer(command, reinterpret_cast<VkBuffer>(copy.gpu_handle),
                                        buffer, 1, &region);
                    });
                planned_.push_back(std::move(copy));
            }
        }
        if (all_memory_ && !record_all(command)) return false;
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        after.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &after, 0, nullptr, 0,
                             nullptr);
        return true;
    }
    bool record_all(VkCommandBuffer command) {
        constexpr uint64_t kStep = host::kDirectMemoryExportStep;   // one import holds this much
        all_copies_.resize(4096);
        const uint32_t count = host::plan_all_guest_results_home(all_copies_);
        // Nothing may stay in the list: the next plan would drop its owners under the handler's lock.
        const auto copies = std::exchange(all_copies_, {});
        for (const host::GuestResultHomeCopy& copy : std::span(copies).first(count)) {
            for (uint64_t done = 0, bytes = 0; done < copy.bytes; done += bytes) {
                const uint64_t phys = copy.phys + done;
                bytes = std::min(copy.bytes - done, kStep - phys % kStep);
                const gpu::GuestMemoryWindow home = all_memory_->physical_window(phys, bytes);
                if (!home) return false;
                const VkBufferCopy region{copy.gpu_offset + done, home.offset, bytes};
                vkCmdCopyBuffer(command, reinterpret_cast<VkBuffer>(copy.gpu_handle), home.buffer,
                                1, &region);
            }
            planned_.push_back(copy);
        }
        return true;
    }
    struct Range {
        uint64_t addr, bytes;
        bool written;
        gpu::GuestMemoryWindow window;
        uint64_t serial;   // of the mapping that `window` belongs to
    };
    std::vector<Range> ranges_;
    std::vector<host::GuestResultHomeCopy> planned_, all_copies_;
    gpu::GuestMemoryImport* all_memory_ = nullptr;   // the dispatch may read any of it
    bool on_gpu_ = false;
    host::GuestResultReader reader_;
};

}   // namespace prosper::frontend
