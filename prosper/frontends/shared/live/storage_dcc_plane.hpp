// The colour-compression metadata of a compute storage image. prosper writes such an image as plain
// texels, never as compressed blocks, so a finished dispatch has to mark the metadata uncompressed
// (0xff) before a compressed view reads the image again.
#pragma once
#include <cstddef>
#include <cstdint>

namespace prosper::gpu {
struct ComputeItem;
struct ShaderResource;
}   // namespace prosper::gpu

namespace prosper::frontend {

struct StorageDccPlane {
    uint8_t* data = nullptr;
    size_t bytes = 0;
    bool in_guest_memory = false;
    bool operator==(const StorageDccPlane&) const = default;
};

// The metadata `resource` names, or an empty plane when it is not compressed. Returns why a
// compressed image cannot be written, or null.
const char* resolve_storage_dcc_plane(const prosper::gpu::ShaderResource& resource,
                                      StorageDccPlane& plane);

// The plane as it is after all submitted work. They wait for work that writes it, unless that is known
// to fill it with one value (gpu/memory/known_fills.hpp).
// Whether the whole plane says "cleared to zero", in which case the texels in memory mean nothing.
bool storage_dcc_plane_is_zero_clear(const StorageDccPlane& plane);
// One code everywhere that is neither "zero" nor "uncompressed": a fast clear to a colour, or one
// compressed block repeated. The image's own bytes are not its texels anywhere.
bool storage_dcc_plane_is_colour_clear(const StorageDccPlane& plane);

bool storage_dcc_plane_is_uncompressed(const StorageDccPlane& plane);

// Marks the plane uncompressed after the image was written as plain texels. `origin` names the writer.
void mark_storage_dcc_uncompressed(const prosper::gpu::ShaderResource& resource,
                                   const StorageDccPlane& plane, const char* origin);
// The same after `item` wrote it. `by_gpu`: the dispatch does it (metadata_reset_in_place.hpp).
void publish_uncompressed_storage_dcc(const prosper::gpu::ShaderResource& resource,
                                      const StorageDccPlane& plane,
                                      const prosper::gpu::ComputeItem& item, uint32_t binding,
                                      bool trace, bool by_gpu = false);

}   // namespace prosper::frontend
