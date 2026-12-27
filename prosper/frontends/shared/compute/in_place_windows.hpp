#pragma once

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/guest_memory_import_vk.hpp"
#include "gpu/resources/atomic_image_staging.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "host/memory/guest_memory_topology.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prosper::frontend {

// One storage buffer of a dispatch, and the guest memory it can be bound over (or no window).
struct InPlaceBinding {
    uint64_t addr = 0, bytes = 0;
    bool writable = false;
    prosper::gpu::GuestMemoryWindow window;
};

// A storage buffer that is nothing but a window of guest memory, with that window.
inline InPlaceBinding in_place_binding(prosper::gpu::GuestMemoryImport& memory,
                                       const prosper::gpu::SpirvDescriptorBinding& descriptor,
                                       const prosper::gpu::ShaderResource& r) {
    InPlaceBinding binding{r.gpu_addr, r.size, descriptor.writable, {}};
    if (descriptor.atomic_access && prosper::gpu::shader_resource_supports_atomic_image_buffer(r)) {
        binding.bytes = prosper::gpu::atomic_image_staging_extents(r).guest_bytes;
        return binding;
    }
    const auto plan = prosper::gpu::plan_storage_buffer_materialization(descriptor, r);
    // Only a copy can be compared with what was there.
    const bool compared =
        descriptor.writable && prosper::gpu::overlaps_retained_depth_metadata(r.gpu_addr, r.size);
    if (plan.valid && !r.host_data && !plan.zero_padded_tail && !compared &&
        plan.logical_bytes == plan.binding_bytes)
        binding.window = memory.window(r.gpu_addr, plan.binding_bytes);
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
    for (InPlaceBinding& binding : bindings)
        binding.writable = std::ranges::any_of(bindings, [&](const InPlaceBinding& other) {
            return other.writable && same(binding, other);
        });
    for (bool again = true; again;) {
        again = false;
        for (const InPlaceBinding& copied : bindings) {
            if (!copied.writable || copied.window || !copied.addr || !copied.bytes) continue;
            for (InPlaceBinding& other : bindings)
                if (other.writable && other.window && overlap(copied, other)) {
                    other.window = {};
                    again = true;
                }
        }
    }
}

}   // namespace prosper::frontend
