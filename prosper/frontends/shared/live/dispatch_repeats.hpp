// dispatch_repeats.hpp -- a dispatch that would change nothing is not run again. What decides it is in
// shared/compute/repeated_dispatches.hpp; this is how the live backend describes a dispatch to it.
//
// Rules: docs/gpu/COMPUTE_IN_CARD_MEMORY.md, "A dispatch that would change nothing".
#pragma once
#include "diagnostics/env_cache.hpp"
#include "diagnostics/exit_census.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/guest_memory_table.hpp"
#include "shared/compute/repeated_dispatches.hpp"
#include "shared/live/live_compute_bound_resources.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace prosper::frontend {

// The name of the contents of a cached buffer. Never the same for two different contents.
inline uint64_t next_buffer_generation() {
    static std::atomic<uint64_t> last{0};
    return last.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline bool repeated_dispatches_are_skipped() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    static const bool enabled = !PROSPER_ENV_ON("PROSPER_RUN_REPEATED_DISPATCHES");
    return enabled;
}

struct DispatchRepeatCensus {
    std::atomic<uint64_t> looked_at{0}, skipped{0};

    static DispatchRepeatCensus& get() {
        // Never destroyed: the report runs after the destructors of statics.
        static DispatchRepeatCensus& census = *[] {
            auto* made = new DispatchRepeatCensus;
            prosper::diagnostics::register_census(nullptr, [made] {
                const uint64_t n = made->looked_at.load(std::memory_order_relaxed);
                if (n)
                    std::fprintf(stderr,
                                 "[compute-repeats] %llu of the %llu dispatches that could be "
                                 "compared would have changed nothing and were not run\n",
                                 static_cast<unsigned long long>(made->skipped.load()),
                                 static_cast<unsigned long long>(n));
                return n != 0;
            });
            return made;
        }();
        return census;
    }
};

// One dispatch, from the moment its buffers are bound until its results are known.
class DispatchRepeat {
public:
    // Only for a dispatch whose every input is known here: no images, no memory loaded by address, no
    // group count that the GPU reads, nothing bound over guest memory itself, no GDS.
    template <typename Context>
    DispatchRepeat(Context& ctx, const prosper::gpu::ComputeItem& item, uint64_t program,
                   const std::vector<BoundBuffer>& buffers) {
        size_t bytes = 0;
        bool writes = false;
        for (const BoundBuffer& buffer : buffers) {
            if (buffer.alias_of != SIZE_MAX) continue;
            if (buffer.in_place || buffer.atomic_image || buffer.output_conflict ||
                prosper::gpu::guest_table_element(*buffer.resource) ||
                (buffer.writable && !buffer.resource->gpu_addr))
                return;
            writes |= buffer.writable;
            if (!buffer.persistent) bytes += buffer.bytes;
            if (bytes > RepeatedDispatches::kDispatchBytes) return;
        }
        if (!writes) return;
        describe(item, program, buffers);
        for (const BoundBuffer& buffer : buffers) {
            if (buffer.alias_of != SIZE_MAX) continue;
            DispatchBufferState state;
            if (buffer.persistent) {
                const auto cached = ctx.buffer_cache.find(buffer.cache_key);
                if (cached == ctx.buffer_cache.end()) return;
                state.generation = cached->second.generation;
            } else {
                void* mapped = nullptr;
                if (ctx.map_memory(buffer.memory, buffer.buffer_offset, buffer.bytes, &mapped) !=
                    VK_SUCCESS)
                    return;
                mapped_.push_back(buffer.memory);
                state.bytes = {static_cast<const uint8_t*>(mapped), buffer.bytes};
            }
            states_.push_back(state);
        }
        DispatchRepeatCensus::get().looked_at.fetch_add(1, std::memory_order_relaxed);
        repeats_ = ctx.repeated_dispatches.repeats(key_, states_);
        if (repeats_)
            DispatchRepeatCensus::get().skipped.fetch_add(1, std::memory_order_relaxed);
        else if (ctx.repeated_dispatches.worth_copying(key_))
            before_ = RepeatedDispatches::copy(states_);
        for (VkDeviceMemory memory : mapped_) ctx.unmap_memory(memory);
    }

    bool repeats() const { return repeats_; }

    // The results are known, and nothing else has touched the buffers yet.
    template <typename Context>
    void completed(Context& ctx, const std::vector<BoundBuffer>& buffers) {
        if (!before_) return;
        const uint8_t* before = before_->bytes.data();
        for (const BoundBuffer& buffer : buffers) {
            if (buffer.alias_of != SIZE_MAX) continue;
            if (buffer.persistent) {
                if (buffer.writable && !buffer.gpu_result_unchanged) return;
                continue;
            }
            if (buffer.writable) {
                void* mapped = nullptr;
                if (ctx.map_memory(buffer.memory, buffer.buffer_offset, buffer.bytes, &mapped) !=
                    VK_SUCCESS)
                    return;
                const bool same = std::memcmp(before, mapped, buffer.bytes) == 0;
                ctx.unmap_memory(buffer.memory);
                if (!same) return;
            }
            before += buffer.bytes;
        }
        ctx.repeated_dispatches.changed_nothing(key_, std::move(*before_));
    }

private:
    template <typename T>
    void add(const T& value) {
        key_.append(reinterpret_cast<const char*>(&value), sizeof value);
    }
    void describe(const prosper::gpu::ComputeItem& item, uint64_t program,
                  const std::vector<BoundBuffer>& buffers) {
        const auto& launch = item.launch;
        add(program);
        add(item.required_subgroup_size);
        for (uint32_t n :
             {launch.threads_x, launch.threads_y, launch.threads_z, launch.local_x, launch.local_y,
              launch.local_z, launch.groups_x, launch.groups_y, launch.groups_z})
            add(n);
        add(item.user_sgprs.size());
        for (uint32_t value : item.user_sgprs) add(value);
        for (const BoundBuffer& buffer : buffers) {
            add(buffer.descriptor_index);
            add(buffer.alias_of);
            add(buffer.writable);
            add(buffer.bytes);
            add(buffer.resource->size);
            add(buffer.buffer_offset);
            add(buffer.resource->gpu_addr);
            // Where a result goes. An input is told by what it holds.
            add(buffer.writable ? reinterpret_cast<uintptr_t>(buffer.resource->host_data)
                                : uintptr_t{0});
        }
    }

    std::string key_;
    std::vector<DispatchBufferState> states_;
    std::vector<VkDeviceMemory> mapped_;
    std::optional<RepeatedDispatches::State> before_;
    bool repeats_ = false;
};

}   // namespace prosper::frontend
