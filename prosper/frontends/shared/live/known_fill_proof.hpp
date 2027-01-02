// known_fill_proof.hpp -- what a dispatch recognised as a fill is known to write.
#pragma once

#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute_bound_resources.hpp"
#include "shared/live/submit_renderer/dcc_write_content.hpp"

#include <array>
#include <cstdint>

namespace prosper::frontend {

// Shared semantic proof survives CPU permission refusal, but carries no memory authority.
struct KnownFillProof {
    const prosper::gpu::ShaderResource* resource = nullptr;
    uint64_t written_bytes = 0;
    std::array<uint32_t, 4> pattern{};

    bool matches(const BoundBuffer& buffer) const {
        const auto* r = buffer.resource;
        return resource && r && buffer.writable && !buffer.atomic_image &&
               buffer.alias_of == SIZE_MAX && !buffer.output_conflict &&
               !resource->table_index_count && !r->table_index_count &&
               r->binding == resource->binding && r->sgpr_base == resource->sgpr_base &&
               r->cls == resource->cls && r->format == resource->format &&
               r->num_components == resource->num_components && r->stride == resource->stride &&
               r->gpu_addr == resource->gpu_addr && r->size == resource->size &&
               r->host_data == resource->host_data &&
               r->host_data_size == resource->host_data_size &&
               r->host_data_prefix_bytes == resource->host_data_prefix_bytes &&
               buffer.bytes == r->size && buffer.guest_bytes == r->size;
    }
    // Such a fill keeps its own buffer: what it writes is what tells the renderer to clear. Retained depth
    // metadata is in_place_binding's question. Any other fill is a program like all others, which
    // writes guest memory itself and for which nobody waits.
    bool clears_a_surface() const {
        return prosper::frontend::submit_renderer::writes_a_tracked_dcc_plane(resource->gpu_addr,
                                                                              resource->size);
    }
    bool full_direct(const BoundBuffer& buffer) const {
        return matches(buffer) && !resource->host_data && !resource->host_data_prefix_bytes &&
               resource->gpu_addr >= 0x1000 && resource->gpu_addr <= UINT64_MAX - resource->size &&
               written_bytes == resource->size && buffer.persistent &&
               !buffer.cache_key.host_data &&
               buffer.cache_key.materialization.semantic ==
                   prosper::gpu::StorageBufferTailSemantic::None &&
               buffer.cache_key.materialization.logical_bytes == written_bytes &&
               buffer.cache_key.materialization.binding_bytes == written_bytes;
    }
};

}   // namespace prosper::frontend
