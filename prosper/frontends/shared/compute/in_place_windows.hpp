#pragma once

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/guest_memory_import_vk.hpp"
#include "gpu/memory/guest_memory_table.hpp"
#include "gpu/resources/atomic_image_staging.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "host/memory/guest_memory_topology.hpp"
#include "shared/compute/result_history.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

namespace prosper::frontend {

// One storage buffer of a dispatch, and the guest memory it can be bound over (or no window).
struct InPlaceBinding {
    uint64_t addr = 0, bytes = 0;
    bool writable = false;
    prosper::gpu::GuestMemoryWindow window;
    const char* why_copied = "";   // where there is no window
    bool possible = false;   // nothing but guest bytes, so a window of them would do
    bool compressed = false;   // its bytes mean nothing without their metadata
};

inline void take_window(prosper::gpu::GuestMemoryImport& memory, InPlaceBinding& binding) {
    if (!binding.possible) return;
    binding.window = memory.window(binding.addr, binding.bytes);
    if (!binding.window) binding.why_copied = memory.last_refusal_name();
}

// A storage buffer that is nothing but a window of guest memory, with that window. `loads_by_address`:
// the program can meet its own outputs in guest memory, so even one that would rather be compared goes
// there, and counts as changed. Without `take`, only `possible` is answered: a window makes the driver
// import the memory around it.
inline InPlaceBinding in_place_binding(prosper::gpu::GuestMemoryImport& memory,
                                       const prosper::gpu::SpirvDescriptorBinding& descriptor,
                                       const prosper::gpu::ShaderResource& r,
                                       bool loads_by_address = false, bool take = true) {
    InPlaceBinding binding{r.gpu_addr, r.size, descriptor.writable, {}, ""};
    if (const auto phys = prosper::gpu::guest_table_element(r)) {
        binding.window = memory.physical_window(*phys, r.size);
        if (!binding.window) binding.why_copied = memory.last_refusal_name();
        return binding;
    }
    if (descriptor.atomic_access && prosper::gpu::shader_resource_supports_atomic_image_buffer(r)) {
        const auto image = prosper::gpu::atomic_image_staging_extents(r);
        binding.bytes = image.guest_bytes;
        if (!image.valid || !image.guest_order || r.host_data) {
            binding.why_copied = "an atomic image in another order";
        } else if (r.compression_enabled) {
            binding.why_copied = "a compressed atomic image";
            binding.compressed = true;
        } else if (!loads_by_address &&
                   prosper::gpu::overlaps_retained_depth_metadata(r.gpu_addr, image.guest_bytes)) {
            binding.why_copied = "it overlaps kept depth metadata";
        } else {
            binding.possible = true;
        }
        if (take) take_window(memory, binding);
        return binding;
    }
    const auto plan = prosper::gpu::plan_storage_buffer_materialization(descriptor, r);
    // Only a copy can be compared with what was there.
    const bool compared = descriptor.writable && !loads_by_address &&
                          prosper::gpu::overlaps_retained_depth_metadata(r.gpu_addr, r.size);
    if (compared) {
        binding.why_copied = "it overlaps kept depth metadata";
    } else if (!plan.valid || r.host_data || plan.zero_padded_tail ||
               plan.logical_bytes != plan.binding_bytes) {
        binding.why_copied = "it is not plain guest bytes";
    } else {
        binding.possible = true;
    }
    if (take) take_window(memory, binding);
    return binding;
}

// The first output that works on a copy, which a load by address in the same program would not see.
// A compressed image does not count: such a load gets its compressed bytes on the console, which tell
// a program nothing. Requiem's culling both draws small triangles into one and loads by address.
// CONFIDENCE: HIGH -- MED that no program loads them just to copy them.
inline const InPlaceBinding*
output_loads_would_miss(const std::vector<InPlaceBinding>& bindings,
                        const std::vector<prosper::gpu::ShaderResource>& resources) {
    for (size_t k = 0; k < bindings.size(); ++k) {
        const InPlaceBinding& output = bindings[k];
        if (output.writable && !output.window && !output.compressed && output.addr &&
            !resources[k].host_data && !prosper::gpu::guest_table_element(resources[k]))
            return &output;
    }
    return nullptr;
}

inline bool windows_overlap(const InPlaceBinding& a, const InPlaceBinding& b) {
    return (a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes) ||
           prosper::guest_memory_topology_relation(a.addr, a.bytes, b.addr, b.bytes) ==
               prosper::GuestMemoryTopologyRelation::Overlap;
}

// An output that works on a copy writes its whole range back when the dispatch is done, with the
// bytes from before the dispatch wherever the shader stored nothing. An output that overlaps it must
// not be in the guest's memory by then: it gives up its window and is copied back in order too.
inline void drop_overwritten_windows(std::vector<InPlaceBinding>& bindings) {
    const auto same = [](const InPlaceBinding& a, const InPlaceBinding& b) {
        return a.addr == b.addr && a.bytes == b.bytes;
    };
    // Bindings of one range share one buffer, so one of them writing makes all of them outputs.
    std::vector<InPlaceBinding> outputs;   // few, where all of guest memory can be bound
    std::ranges::copy_if(bindings, std::back_inserter(outputs), &InPlaceBinding::writable);
    for (InPlaceBinding& binding : bindings)
        binding.writable = std::ranges::any_of(
            outputs, [&](const InPlaceBinding& output) { return same(binding, output); });
    for (bool again = true; again;) {
        again = false;
        for (const InPlaceBinding& copied : bindings) {
            if (!copied.writable || copied.window || !copied.addr || !copied.bytes) continue;
            for (InPlaceBinding& other : bindings)
                if (other.writable && other.window && windows_overlap(copied, other)) {
                    other.window = {};
                    other.why_copied = "it overlaps an output that is a copy";
                    again = true;
                }
        }
    }
}

// Where windows are only for copies, the GPU copies a range to its own memory for the shader and, if it
// is an output, all of it back. That saves the CPU a wait and two copies for an output, and a wait for
// an input that an earlier dispatch is still writing; `awaited` tells which those are. Any other input
// keeps to the buffer cache, which knows when nothing changed and nothing has to be copied. So does an
// output whose results usually repeat (`history`): only a comparison shows that nothing changed.
//
// `window` is asked last: it locks memory and takes time the first time. The bindings have to agree on
// who is `writable` (drop_overwritten_windows).
template <class Awaited, class Window>
void take_windows_worth_copying(std::vector<InPlaceBinding>& bindings, ResultHistory& history,
                                Awaited&& awaited, Window&& window) {
    constexpr uint64_t kLargest = uint64_t{32} << 20;   // as for copies from host buffers
    // All of them share one block with what is copied from host buffers. What does not fit there is
    // bound where it lies, and the shader would fetch it over the bus.
    constexpr uint64_t kTogether = uint64_t{48} << 20;
    uint64_t taken = 0;
    for (size_t i = 0; i < bindings.size(); ++i) {
        InPlaceBinding& binding = bindings[i];
        if (!binding.possible) continue;
        // One range gets one answer.
        const auto same = std::find_if(bindings.begin(), bindings.begin() + i, [&](const auto& b) {
            return b.possible && b.addr == binding.addr && b.bytes == binding.bytes;
        });
        if (same != bindings.begin() + i) {
            binding.window = same->window;
            binding.why_copied = same->why_copied;
            continue;
        }
        // Two outputs that overlap without being the same would each bring back stale bytes of the
        // other. And where one binding of a range needs a comparison, the range gets no window.
        const bool clash =
            binding.writable && std::ranges::any_of(bindings, [&](const InPlaceBinding& other) {
                return other.writable && other.addr && other.bytes &&
                       (!other.possible || other.addr != binding.addr ||
                        other.bytes != binding.bytes) &&
                       windows_overlap(binding, other);
            });
        if (clash)
            binding.why_copied = "it overlaps another output";
        else if (binding.bytes > kLargest || taken + binding.bytes > kTogether)
            binding.why_copied = "it is large";
        else if (!binding.writable && !awaited(binding.addr, binding.bytes))
            binding.why_copied = "it is an input that no dispatch writes";
        else if (binding.writable && !history.may_go_unseen(binding.addr, binding.bytes))
            binding.why_copied = "its result may be the same again";
        else {
            binding.window = window(binding.addr, binding.bytes);
            if (binding.window)
                taken += binding.bytes;
            else
                binding.why_copied = "guest memory cannot be imported there";
        }
    }
}

}   // namespace prosper::frontend
