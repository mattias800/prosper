#pragma once

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/guest_memory_import_vk.hpp"
#include "gpu/memory/guest_memory_table.hpp"
#include "gpu/resources/atomic_image_staging.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "host/memory/guest_memory_topology.hpp"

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
};

// A storage buffer that is nothing but a window of guest memory, with that window. `loads_by_address`:
// the program can meet its own outputs in guest memory, so even one that would rather be compared goes
// there, and counts as changed.
inline InPlaceBinding in_place_binding(prosper::gpu::GuestMemoryImport& memory,
                                       const prosper::gpu::SpirvDescriptorBinding& descriptor,
                                       const prosper::gpu::ShaderResource& r,
                                       bool loads_by_address = false) {
    InPlaceBinding binding{r.gpu_addr, r.size, descriptor.writable, {}, ""};
    if (const auto phys = prosper::gpu::guest_table_element(r)) {
        binding.window = memory.physical_window(*phys, r.size);
        return binding;
    }
    if (descriptor.atomic_access && prosper::gpu::shader_resource_supports_atomic_image_buffer(r)) {
        const auto image = prosper::gpu::atomic_image_staging_extents(r);
        binding.bytes = image.guest_bytes;
        if (!image.valid || !image.guest_order || r.host_data) {
            binding.why_copied = "an atomic image in another order";
        } else if (r.compression_enabled) {
            binding.why_copied = "a compressed atomic image";
        } else if (!loads_by_address &&
                   prosper::gpu::overlaps_retained_depth_metadata(r.gpu_addr, image.guest_bytes)) {
            binding.why_copied = "it overlaps kept depth metadata";
        } else {
            binding.window = memory.window(r.gpu_addr, image.guest_bytes);
            if (!binding.window) binding.why_copied = memory.last_refusal_name();
        }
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
        binding.window = memory.window(r.gpu_addr, plan.binding_bytes);
        if (!binding.window) binding.why_copied = memory.last_refusal_name();
    }
    return binding;
}

// An output that works on a copy writes its whole range back when the dispatch is done, with the
// bytes from before the dispatch wherever the shader stored nothing. An output that overlaps it must
// not be in the guest's memory by then: it gives up its window and is copied back in order too.
inline void drop_overwritten_windows(std::vector<InPlaceBinding>& bindings) {
    const auto same = [](const InPlaceBinding& a, const InPlaceBinding& b) {
        return a.addr == b.addr && a.bytes == b.bytes;
    };
    const auto overlap = [](const InPlaceBinding& a, const InPlaceBinding& b) {
        return (a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes) ||
               prosper::guest_memory_topology_relation(a.addr, a.bytes, b.addr, b.bytes) ==
                   prosper::GuestMemoryTopologyRelation::Overlap;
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
                if (other.writable && other.window && overlap(copied, other)) {
                    other.window = {};
                    other.why_copied = "it overlaps an output that is a copy";
                    again = true;
                }
        }
    }
}

}   // namespace prosper::frontend
