#include "shared/live/storage_dcc_plane.hpp"

#include "gpu/capture/gpu_capture.hpp"
#include "gpu/capture/writer_provenance.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "host/memory/gpu_completion.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "shared/live/output_write_notify.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace prosper::frontend {
using namespace prosper::gpu;

const char* resolve_storage_dcc_plane(const ShaderResource& resource, StorageDccPlane& plane) {
    plane = {};
    if (!resource.compression_enabled) return nullptr;
    uint64_t bytes = gpu_capture_dcc_metadata_footprint(resource);
    if (resource.img_dim == 5u && resource.depth > 1u) {
        // The capture format counts one layer of an array. A dispatch writes them all.
        ShaderResource layers = resource;
        layers.img_dim = 2u;   // a volume's slices are laid out as an array's layers are
        const uint64_t whole = gpu_capture_dcc_metadata_footprint(layers);
        if (!resource.dcc_metadata_host_data || resource.dcc_metadata_host_data_size >= whole)
            bytes = whole;
    }
    if (!resource.metadata_addr || !bytes || bytes > UINT32_MAX)
        return "DCC metadata extent is unsupported";
    if (resource.dcc_metadata_host_data) {
        if (resource.dcc_metadata_host_data_size < bytes)
            return "replay DCC metadata backing is truncated";
        plane.data = resource.dcc_metadata_host_data;
    } else {
        if (!guest_readable(resource.metadata_addr, static_cast<uint32_t>(bytes)))
            return "live DCC metadata backing is unreadable";
        plane.data = reinterpret_cast<uint8_t*>(uintptr_t(resource.metadata_addr));
    }
    plane.bytes = static_cast<size_t>(bytes);
    return nullptr;
}

// CONFIDENCE: HIGH -- code 0x00 clears every component to zero whatever the format
// (gfx10_dcc_fast_clear_rgba8).
bool storage_dcc_plane_is_zero_clear(const StorageDccPlane& plane) {
    return plane.bytes &&
           std::all_of(plane.data, plane.data + plane.bytes, [](uint8_t code) { return !code; });
}

bool storage_dcc_plane_is_colour_clear(const StorageDccPlane& plane) {
    return plane.bytes && plane.data[0] != 0x00 && plane.data[0] != 0xff &&
           std::all_of(plane.data, plane.data + plane.bytes,
                       [&](uint8_t code) { return code == plane.data[0]; });
}

namespace {
bool says_uncompressed(const StorageDccPlane& plane) {
    return std::all_of(plane.data, plane.data + plane.bytes,
                       [](uint8_t code) { return code == 0xff; });
}
}   // namespace

void mark_storage_dcc_uncompressed(const ShaderResource& resource, const StorageDccPlane& plane,
                                   const char* origin) {
    if (!plane.data || !plane.bytes) return;
    prosper::host::guest_write_watch_notify_host_write(reinterpret_cast<uintptr_t>(plane.data),
                                                       plane.bytes);
    std::memset(plane.data, 0xff, plane.bytes);
    // This announcement lands on `metadata_addr`, which for a DEPTH surface is its HTILE base -- and
    // the DS cache treats an HTILE overlap as "may describe both aspects" and invalidates depth as
    // well as stencil. So this reset can discard a retained depth image. Tagged so that consequence
    // is attributable rather than appearing as an anonymous `gpu` write; whether it SHOULD
    // invalidate is a separate question that needs the operation's real HTILE semantics proven.
    set_guest_gpu_write_origin(origin);
    notify_metadata_output_write(&resource, plane.data, plane.bytes);
    set_guest_gpu_write_origin(nullptr);
}

void publish_uncompressed_storage_dcc(const ShaderResource& resource, const StorageDccPlane& plane,
                                      const ComputeItem& item, uint32_t binding, bool trace) {
    if (!plane.data || !plane.bytes) return;
    if (!resource.dcc_metadata_host_data && !says_uncompressed(plane)) {
        // Work that still runs may read those bytes in place.
        prosper::gpu::retire_deferred_graphics();
        prosper::host::wait_for_submitted_gpu_work();
    }
    mark_storage_dcc_uncompressed(resource, plane, "compute-writeback(metadata-reset)");
    if (!resource.dcc_metadata_host_data && writer_provenance_enabled())
        record_guest_write(GuestWriterKind::ComputeBuffer, resource.metadata_addr, plane.bytes,
                           item.submit_no, item.dispatch_index, item.command_order, item.code_addr);
    if (trace)
        std::fprintf(stderr,
                     "[compute]   DCC uncompressed binding=%u meta=0x%llx bytes=%zu code=0xff\n",
                     binding, static_cast<unsigned long long>(resource.metadata_addr), plane.bytes);
}

}   // namespace prosper::frontend
