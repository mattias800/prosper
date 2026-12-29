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
#include <vector>

namespace prosper::frontend {
namespace {
using prosper::host::GuestWriteWatch;
using prosper::host::GuestWriteWatchQuery;

using prosper::gpu::HtileLayer;

struct Plane {
    GuestWriteWatch watch;
    std::vector<HtileLayer> layers;
};

std::vector<HtileLayer> read_layers(std::span<const uint8_t> metadata, uint32_t layers) {
    std::vector<HtileLayer> out;
    out.reserve(layers);
    const size_t bytes = metadata.size() / layers;
    for (uint32_t layer = 0; layer < layers; ++layer)
        out.push_back(prosper::gpu::gfx10_htile_layer(metadata.subspan(layer * bytes, bytes)));
    return out;
}
}   // namespace

std::vector<HtileLayer> depth_array_htile(const prosper::gpu::ShaderResource& r) {
    if (!r.compression_enabled || !r.metadata_addr || r.img_dim != 5u || r.num_components > 1u ||
        r.format != prosper::gpu::DataFormat::Float32)
        return {};
    const size_t bytes = prosper::gpu::gfx10_htile_metadata_bytes(r.width, r.height, r.depth,
                                                                  r.tile_mode, r.meta_pipe_aligned);
    if (!bytes || bytes > UINT32_MAX) return {};
    if (r.dcc_metadata_host_data)
        return r.dcc_metadata_host_data_size < bytes
                   ? std::vector<HtileLayer>{}
                   : read_layers({r.dcc_metadata_host_data, bytes}, r.depth);

    static std::mutex mutex;
    static std::map<std::pair<uint64_t, size_t>, Plane>& planes =
        *new std::map<std::pair<uint64_t, size_t>, Plane>();
    const std::lock_guard<std::mutex> lock(mutex);
    if (planes.size() >= 256) planes.clear();
    Plane& plane = planes[{r.metadata_addr, bytes}];
    if (plane.watch && plane.layers.size() == r.depth &&
        plane.watch.query() == GuestWriteWatchQuery::Unchanged)
        return plane.layers;
    // Armed before the bytes are read, so that a write in between is not missed.
    if (!plane.watch || !plane.watch.rearm())
        plane.watch = GuestWriteWatch::create(r.metadata_addr, bytes);
    plane.layers.clear();
    if (prosper::gpu::guest_readable(r.metadata_addr, static_cast<uint32_t>(bytes)))
        plane.layers =
            read_layers({reinterpret_cast<const uint8_t*>(r.metadata_addr), bytes}, r.depth);
    return plane.layers;
}

bool depth_array_is_cleared(const prosper::gpu::ShaderResource& r) {
    const std::vector<HtileLayer> layers = depth_array_htile(r);
    return !layers.empty() && std::ranges::all_of(layers, [](HtileLayer layer) {
        return layer == HtileLayer::Cleared;
    });
}
}   // namespace prosper::frontend
