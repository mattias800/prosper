// The buffers of one compute dispatch, in the graphics card's own memory (#5718).
//
// prosper keeps every storage buffer in host memory, because guest bytes go in and results come out
// by CPU. On a discrete GPU each load and store of the shader then crosses the bus on its own: a
// Kena program that reads and links lists took 6.2 ms per dispatch there and 0.05 ms in device
// memory. So the shader works on a device copy. Bulk copies in the dispatch's own command buffer
// fill it from the host buffer and bring results back, and nothing else sees the difference: once
// the dispatch has completed, the host buffer holds what it always held.
//
// - A buffer that stays in the compute buffer cache keeps its device copy, and is only filled again
//   after its host bytes have changed.
// - The others share one block that the context keeps and every dispatch fills anew. On the queue a
//   fill waits for the dispatches ahead of it, so the CPU need not.
// - Whatever finds no device memory is bound from host memory, as before. Guest memory in several
//   pieces cannot be bound, so it is only used where the shared block already has room for it
//   (`window_for_dispatch`); otherwise the buffer gets host memory like any other.
// - A result that was the same as the one before last time is probably the same again. Then no copy
//   brings it back: the comparison of the two, which runs on the card, writes the words that did
//   change to the host buffer. That is slower than a copy if everything changed, and it is nothing
//   at all if nothing did.
#pragma once
#include "diagnostics/exit_census.hpp"
#include "gpu/memory/guest_memory_import_vk.hpp"
#include "shared/live/discrete_compute_memory.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace prosper::frontend {

struct DispatchDeviceBufferStats {
    std::atomic<uint64_t> dispatches{0}, filled_bytes{0}, returned_bytes{0};
    std::atomic<uint64_t> host_bindings{0};   // bound from host memory although a card has its own
    std::atomic<uint64_t> uncopied_bytes{0};   // results the comparison brings home
};
// Never destroyed: the report runs at exit.
inline DispatchDeviceBufferStats& dispatch_device_buffer_stats() {
    static DispatchDeviceBufferStats* stats = [] {
        prosper::diagnostics::register_census("PROSPER_NO_DEVICE_BUFFER_CENSUS", [] {
            const DispatchDeviceBufferStats& all = dispatch_device_buffer_stats();
            const uint64_t dispatches = all.dispatches.load();
            if (!dispatches) return false;
            std::fprintf(stderr,
                         "[device-buffers] %llu compute dispatches worked in device memory: "
                         "%.1f MiB copied in, %.1f MiB back, %.1f MiB not copied back because only "
                         "changes were written; %llu buffers stayed in host memory\n",
                         static_cast<unsigned long long>(dispatches),
                         static_cast<double>(all.filled_bytes.load()) / 1048576.0,
                         static_cast<double>(all.returned_bytes.load()) / 1048576.0,
                         static_cast<double>(all.uncopied_bytes.load()) / 1048576.0,
                         static_cast<unsigned long long>(all.host_bindings.load()));
            return true;
        });
        return new DispatchDeviceBufferStats();
    }();
    return *stats;
}

// The lasting device copy of a cached host buffer.
struct CachedDeviceCopy {
    DeviceBuffer storage;
    bool current = false;   // holds the bytes of the host buffer
    bool result_repeats = false;   // the last comparison found the result unchanged
    // Only while no dispatch uses it.
    template <class Context>
    void drop(Context& ctx) {
        storage.destroy(ctx);
        current = false;
    }
};

// One binding: in, what the dispatch has; out, what the shader is given.
struct DispatchDeviceBinding {
    VkBuffer host = VK_NULL_HANDLE;   // a buffer of prosper's, or a window of guest memory
    bool guest = false;   // the latter: what is copied there has arrived
    // That window, if it is several runs of memory. Copies can do that, but no shader can be given it.
    const prosper::gpu::GuestMemoryWindow* scattered = nullptr;
    VkDeviceSize offset = 0, bytes = 0;   // the window the shader sees
    VkDeviceSize host_bytes = 0;   // all of `host`
    CachedDeviceCopy* cached = nullptr;   // null: not in the buffer cache
    bool writable = false;
    bool unchanged = false;   // the host bytes are those of the last use
    VkBuffer shader_buffer = VK_NULL_HANDLE;
    VkDeviceSize shader_offset = 0;
};

// Makes a block that dispatches share at least `size` large. False: it stays as it was.
template <class Context>
bool grow_shared_block(Context& ctx, DeviceBuffer& shared, VkDeviceSize size) {
    if (shared.buffer && shared.bytes >= size) return true;
    if (ctx.completion_unproven) return false;   // the GPU may never have let go of the old one
    DeviceBuffer larger;
    if (!larger.create(ctx, size, "compute buffers")) return false;
    if (shared.buffer) ctx.retire_chained(true);   // a dispatch may still be using it
    if (ctx.completion_unproven) {
        larger.destroy(ctx);
        return false;
    }
    shared.destroy(ctx);
    shared = larger;
    return true;
}

class DispatchDeviceBuffers {
public:
    // A copy moves the whole buffer, whatever little of it the shader touches. So a large input is
    // copied once it is used a second time, and a very large output stays in host memory.
    static constexpr VkDeviceSize kOnceBytes = VkDeviceSize{1} << 20;
    static constexpr VkDeviceSize kWritableBytes = VkDeviceSize{32} << 20;
    static constexpr VkDeviceSize kSharedBytes = VkDeviceSize{64} << 20;

    // Call on completion of the setup, before descriptors are written. `shared` is the context's
    // block for buffers without a lasting copy. False: there is no device memory for a buffer that
    // cannot be bound where it is.
    template <class Context>
    [[nodiscard]] bool plan(Context& ctx, DeviceBuffer& shared, VkDeviceSize offset_alignment,
                            std::vector<DispatchDeviceBinding>& bindings) {
        const VkDeviceSize align = std::max<VkDeviceSize>(offset_alignment, 16);
        VkDeviceSize shared_bytes = 0;
        const auto share = [&](DispatchDeviceBinding& binding) {
            binding.shader_buffer = VK_NULL_HANDLE;   // filled in below
            binding.shader_offset = shared_bytes;
            shared_bytes = (shared_bytes + binding.bytes + align - 1) / align * align;
        };
        // First, while there is room for them (take_windows_worth_copying sees to that).
        for (DispatchDeviceBinding& binding : bindings)
            if (binding.scattered) share(binding);
        for (DispatchDeviceBinding& binding : bindings) {
            if (binding.scattered) continue;
            binding.shader_buffer = binding.host;
            binding.shader_offset = binding.offset;
            if (!binding.host) continue;
            // Every window of a written buffer gets the same place: one dispatch sees one buffer.
            const bool written = is_written(binding, bindings);
            if (written && binding.host_bytes > kWritableBytes) {
                abandon(binding);
            } else if (binding.cached) {
                plan_cached(ctx, binding, written);
            } else if (shared_bytes + binding.bytes <= kSharedBytes) {
                share(binding);
            }
        }
        if (shared_bytes > shared.bytes) {
            VkDeviceSize size = VkDeviceSize{1} << 20;
            while (size < shared_bytes) size *= 2;
            grow_shared_block(ctx, shared, size);
        }
        const bool room = shared.buffer && shared_bytes <= shared.bytes;
        for (DispatchDeviceBinding& binding : bindings) {
            if (!binding.host || binding.shader_buffer) continue;
            if (!room) {
                if (binding.scattered) return false;
                binding.shader_buffer = binding.host;
                binding.shader_offset = binding.offset;
                continue;
            }
            binding.shader_buffer = shared.buffer;
            const auto copy = [&](VkBuffer host, VkDeviceSize offset, VkDeviceSize at,
                                  VkDeviceSize bytes) {
                const VkDeviceSize device = binding.shader_offset + at;
                fills_.push_back({host, shared.buffer, {offset, device, bytes}});
                if (binding.writable)
                    returns_.push_back(
                        {shared.buffer, host, {device, offset, bytes}, binding.guest});
            };
            if (binding.scattered)
                prosper::gpu::for_window_runs(*binding.scattered, 0, binding.bytes, copy);
            else
                copy(binding.host, binding.offset, 0, binding.bytes);
        }
        for (const DispatchDeviceBinding& binding : bindings)
            if (binding.host && binding.shader_buffer == binding.host)
                dispatch_device_buffer_stats().host_bindings.fetch_add(1,
                                                                       std::memory_order_relaxed);
        if (!fills_.empty() || !used_.empty())
            dispatch_device_buffer_stats().dispatches.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // Before the dispatch, in its command buffer.
    void record_fill(VkCommandBuffer command) const {
        if (fills_.empty() && used_.empty()) return;
        // A device copy was last used by an earlier submission.
        barrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        if (fills_.empty()) return;
        dispatch_device_buffer_stats().filled_bytes.fetch_add(copy_all(command, fills_),
                                                              std::memory_order_relaxed);
        barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    // Call after plan(). True: `host` gets no copy, and the comparison has to write every change of
    // the result to it. The host buffer must hold the previous result now.
    bool leave_to_comparison(VkBuffer host, VkDeviceSize bytes) {
        const auto of_host = [&](const Copy& copy) { return copy.to == host; };
        const auto partial = [&](const Copy& copy) {
            return of_host(copy) && (copy.region.dstOffset || copy.region.size != bytes);
        };
        if (std::none_of(returns_.begin(), returns_.end(), of_host) ||
            std::any_of(returns_.begin(), returns_.end(), partial))
            return false;
        std::erase_if(returns_, of_host);
        compared_.push_back(host);
        dispatch_device_buffer_stats().uncopied_bytes.fetch_add(bytes, std::memory_order_relaxed);
        return true;
    }

    // After the dispatch and before the comparison: afterwards the host buffers hold the results,
    // readable by the host and by later commands.
    void record_return(VkCommandBuffer command) const {
        if (!compared_.empty())
            barrier(command,
                    VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                        VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        if (returns_.empty()) return;
        barrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        dispatch_device_buffer_stats().returned_bytes.fetch_add(copy_all(command, returns_),
                                                                std::memory_order_relaxed);
        barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
        for (size_t i = 0; i < returns_.size(); ++i)
            if (!i || returns_[i].to != returns_[i - 1].to)
                prosper::gpu::record_host_read_barrier(command, returns_[i].to);
    }

    // After the comparison: the same for the results that were left to it.
    void record_compared(VkCommandBuffer command) const {
        if (compared_.empty()) return;
        barrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
        for (const VkBuffer host : compared_)
            prosper::gpu::record_host_read_barrier(
                command, host, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }

    // The CPU has to take a result from a host buffer, so it has to wait for the dispatch.
    bool has_results() const {
        return !compared_.empty() || std::any_of(returns_.begin(), returns_.end(),
                                                 [](const Copy& copy) { return !copy.to_guest; });
    }
    // The dispatch has completed, or was submitted and everything after it is ordered behind it.
    // Without this call no lasting copy is trusted.
    void completed() {
        for (CachedDeviceCopy* copy : used_) copy->current = true;
    }

private:
    struct Copy {
        VkBuffer from, to;
        VkBufferCopy region;
        bool to_guest = false;
    };

    // Through this binding or another window of the same cached buffer.
    static bool is_written(const DispatchDeviceBinding& binding,
                           const std::vector<DispatchDeviceBinding>& bindings) {
        return binding.writable ||
               (binding.cached &&
                std::any_of(bindings.begin(), bindings.end(), [&](const auto& other) {
                    return other.writable && other.cached == binding.cached;
                }));
    }

    // The shader writes the host buffer itself, so a lasting copy no longer matches.
    static void abandon(const DispatchDeviceBinding& binding) {
        if (binding.cached) binding.cached->current = false;
    }

    template <class Context>
    void plan_cached(Context& ctx, DispatchDeviceBinding& binding, bool written) {
        CachedDeviceCopy& copy = *binding.cached;
        const bool known = std::find(used_.begin(), used_.end(), &copy) != used_.end();
        if (!known && !copy.current && !written && !binding.unchanged &&
            binding.host_bytes > kOnceBytes)
            return;
        if (!copy.storage.buffer &&
            !copy.storage.create(ctx, binding.host_bytes, "a compute buffer"))
            return abandon(binding);
        const VkBufferCopy whole{0, 0, binding.host_bytes};
        if (!known) {
            if (!copy.current) fills_.push_back({binding.host, copy.storage.buffer, whole});
            copy.current = false;   // until completed()
            used_.push_back(&copy);
        }
        if (binding.writable) returns_.push_back({copy.storage.buffer, binding.host, whole});
        binding.shader_buffer = copy.storage.buffer;
    }

    static VkDeviceSize copy_all(VkCommandBuffer command, const std::vector<Copy>& copies) {
        VkDeviceSize bytes = 0;
        std::vector<VkBufferCopy> regions;   // between the same two buffers
        for (size_t i = 0; i < copies.size(); ++i) {
            const Copy& copy = copies[i];
            regions.push_back(copy.region);
            bytes += copy.region.size;
            if (i + 1 < copies.size() && copies[i + 1].from == copy.from &&
                copies[i + 1].to == copy.to)
                continue;
            vkCmdCopyBuffer(command, copy.from, copy.to, static_cast<uint32_t>(regions.size()),
                            regions.data());
            regions.clear();
        }
        return bytes;
    }

    static void barrier(VkCommandBuffer command, VkPipelineStageFlags from, VkAccessFlags wrote,
                        VkPipelineStageFlags to, VkAccessFlags uses) {
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        memory.srcAccessMask = wrote;
        memory.dstAccessMask = uses;
        vkCmdPipelineBarrier(command, from, to, 0, 1, &memory, 0, nullptr, 0, nullptr);
    }

    std::vector<Copy> fills_, returns_;
    std::vector<VkBuffer> compared_;   // host buffers the comparison writes changes to
    std::vector<CachedDeviceCopy*> used_;   // map nodes: pinned by the dispatch, so they stay put
};

// Whether shaders work on copies in the card's memory, so that a buffer need not be one run of memory.
template <class Context>
bool dispatch_buffers_are_copied(const Context& ctx, bool discrete) {
    return compute_device_buffers_enabled() &&
           host_memory_crosses_bus(discrete, ctx.memory, UINT32_MAX);
}

// For comparisons: a buffer that the guest mapped in several physical runs is copied by the CPU, and
// the dispatch that writes it is waited for.
inline bool scattered_results_are_copied_by_cpu() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    static const bool by_cpu = PROSPER_ENV_ON("PROSPER_COPY_SCATTERED_RESULTS_BY_CPU");
    return by_cpu;
}

// Guest memory for a buffer of a dispatch. In several runs only where plan_device_buffers makes a copy,
// and only once the shared block has its full size, so that the copy is sure to have a place.
template <class Context>
prosper::gpu::GuestMemoryWindow window_for_dispatch(Context& ctx, bool discrete, uint64_t addr,
                                                    uint64_t bytes) {
    if (!dispatch_buffers_are_copied(ctx, discrete) || scattered_results_are_copied_by_cpu())
        return ctx.guest_memory.window(addr, bytes);
    auto window = ctx.guest_memory.copy_window(addr, bytes);
    if (!window.pieces.empty() &&
        !grow_shared_block(ctx, ctx.shared_device_buffer, DispatchDeviceBuffers::kSharedBytes))
        return {};
    return window;
}

// Chooses what the shader is given for every buffer of a dispatch. False: as for `plan`.
// `Context` also supplies `buffer_cache`, `shared_device_buffer` and `storage_buffer_offset_alignment`.
template <class Context, class Buffers>
[[nodiscard]] bool plan_device_buffers(Context& ctx, Buffers& buffers, bool discrete,
                                       DispatchDeviceBuffers& device_buffers) {
    for (auto& buffer : buffers) {
        buffer.shader_buffer = buffer.buffer;
        buffer.shader_offset = buffer.buffer_offset;
    }
    if (!dispatch_buffers_are_copied(ctx, discrete)) return true;
    std::vector<DispatchDeviceBinding> bindings(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        const auto& buffer = buffers[i];
        // Guest memory that shaders bind has to be seen as it changes.
        if (buffer.alias_of != SIZE_MAX || (buffer.in_place && !ctx.guest_memory.copies_only()))
            continue;
        auto& binding = bindings[i];
        binding.guest = buffer.in_place;
        if (buffer.in_place && !buffer.window.pieces.empty()) binding.scattered = &buffer.window;
        binding.host = buffer.buffer;
        binding.offset = buffer.buffer_offset;
        binding.bytes = binding.host_bytes = buffer.bytes;
        binding.writable = buffer.writable;
        binding.unchanged = buffer.upload_skipped;
        if (!buffer.persistent) continue;
        const auto cached = ctx.buffer_cache.find(buffer.cache_key);
        if (cached == ctx.buffer_cache.end()) continue;
        binding.cached = &cached->second.device_copy;
        binding.host_bytes = cached->first.bytes;
    }
    if (!device_buffers.plan(ctx, ctx.shared_device_buffer, ctx.storage_buffer_offset_alignment,
                             bindings))
        return false;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t owner = buffers[i].alias_of == SIZE_MAX ? i : buffers[i].alias_of;
        if (!bindings[owner].host) continue;
        buffers[i].shader_buffer = bindings[owner].shader_buffer;
        buffers[i].shader_offset = bindings[owner].shader_offset;
    }
    return true;
}

// The host buffer that the comparison of `buffer` should write changes to. Null: it is not needed,
// because the host buffer is what the shader wrote or gets a copy.
template <class Context, class Buffer>
VkBuffer compared_host_buffer(Context& ctx, const Buffer& buffer, VkDeviceSize bytes,
                              DispatchDeviceBuffers& device_buffers) {
    if (!unchanged_results_stay_on_card() || buffer.shader_buffer == buffer.buffer)
        return VK_NULL_HANDLE;
    const auto cached = ctx.buffer_cache.find(buffer.cache_key);
    if (cached == ctx.buffer_cache.end() || !cached->second.device_copy.result_repeats ||
        !device_buffers.leave_to_comparison(buffer.buffer, bytes))
        return VK_NULL_HANDLE;
    return buffer.buffer;
}

// What the comparison of a completed dispatch found.
template <class Context, class Buffer>
void note_compared_result(Context& ctx, Buffer& buffer, bool unchanged) {
    buffer.gpu_result_unchanged = unchanged;
    const auto cached = ctx.buffer_cache.find(buffer.cache_key);
    if (cached != ctx.buffer_cache.end()) cached->second.device_copy.result_repeats = unchanged;
}

}   // namespace prosper::frontend
