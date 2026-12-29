#include "shared/live/cleared_depth_array.hpp"

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/texture/tile.hpp"
#include "host/memory/guest_write_watch.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <span>
#include <utility>

namespace prosper::frontend {
namespace {
using prosper::host::GuestWriteWatch;
using prosper::host::GuestWriteWatchQuery;

struct Plane {
    GuestWriteWatch watch;
    bool cleared = false;
};

bool all_zero(const uint8_t* bytes, size_t count) {
    return std::ranges::all_of(std::span(bytes, count), [](uint8_t value) { return value == 0; });
}
}   // namespace

bool depth_array_is_cleared(const prosper::gpu::ShaderResource& r) {
    if (!r.compression_enabled || !r.metadata_addr || r.img_dim != 5u || r.num_components > 1u ||
        r.format != prosper::gpu::DataFormat::Float32)
        return false;
    const size_t bytes = prosper::gpu::gfx10_htile_metadata_bytes(r.width, r.height, r.depth,
                                                                  r.tile_mode, r.meta_pipe_aligned);
    if (!bytes || bytes > UINT32_MAX) return false;
    if (r.dcc_metadata_host_data)
        return r.dcc_metadata_host_data_size >= bytes && all_zero(r.dcc_metadata_host_data, bytes);

    static std::mutex mutex;
    static std::map<std::pair<uint64_t, size_t>, Plane>& planes =
        *new std::map<std::pair<uint64_t, size_t>, Plane>();
    const std::lock_guard<std::mutex> lock(mutex);
    if (planes.size() >= 256) planes.clear();
    Plane& plane = planes[{r.metadata_addr, bytes}];
    if (plane.watch && plane.watch.query() == GuestWriteWatchQuery::Unchanged) return plane.cleared;
    // Armed before the bytes are read, so that a write in between is not missed.
    if (!plane.watch || !plane.watch.rearm())
        plane.watch = GuestWriteWatch::create(r.metadata_addr, bytes);
    plane.cleared = prosper::gpu::guest_readable(r.metadata_addr, static_cast<uint32_t>(bytes)) &&
                    all_zero(reinterpret_cast<const uint8_t*>(r.metadata_addr), bytes);
    return plane.cleared;
}
}   // namespace prosper::frontend
