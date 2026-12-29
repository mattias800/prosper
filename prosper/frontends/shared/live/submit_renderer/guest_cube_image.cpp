#include "shared/live/submit_renderer/guest_cube_image.hpp"

#include "gpu/resources/cube_sampling.hpp"
#include "gpu/resources/linear_row_pitch.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/texture/bc_decode.hpp"
#include "gpu/texture/tile.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "shared/live/live_renderer.hpp"
#include "shared/live/submit_renderer/guest_layers.hpp"
#include "shared/live/submit_renderer/image_resources.hpp"
#include "shared/live/submit_renderer/native_texel_format.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace prosper::frontend::submit_renderer {
namespace {

using prosper::gpu::MipChainLevel;
using prosper::gpu::MipChainPlan;
using prosper::gpu::ShaderResource;

constexpr uint32_t kFaces = 6;   // of one cube
constexpr uint32_t kMostFaces = 341 * kFaces;   // an image has at most 2048 layers

// The colour of every face that the metadata calls cleared as a whole; the others are read as plain
// texels, as other textures are. `metadata` may end before the last face, as that of a capture does.
std::vector<std::optional<ClearColour>> cleared_faces(const ShaderResource& cube, uint32_t faces,
                                                      const std::vector<uint8_t>& metadata,
                                                      size_t face_bytes) {
    std::vector<std::optional<ClearColour>> out(faces);
    if (!face_bytes) return out;
    const auto clear_of = [&](size_t begin, size_t bytes) -> std::optional<ClearColour> {
        ClearColour clear{};
        if (begin + bytes > metadata.size() || !prosper::gpu::gfx10_dcc_fast_clear_rgba8(
                                                   clear.data(), 1, metadata.data() + begin, bytes,
                                                   cube.num_components, cube.alpha_is_on_msb))
            return std::nullopt;
        return clear;
    };
    if (faces == kFaces || !prosper::gpu::cube_metadata_is_by_face(cube)) {
        std::ranges::fill(out, clear_of(0, face_bytes * faces));
        return out;
    }
    for (uint32_t face = 0; face < faces; ++face)
        out[face] = clear_of(face * face_bytes, face_bytes);
    return out;
}

// Everything of the descriptor that places the faces and levels or says what their texels are.
struct CubeKey {
    uint64_t address = 0;
    uintptr_t captured = 0;
    uint32_t size = 0, format = 0, channels = 0, tile = 0, levels = 0, row_pitch = 0;
    uint32_t layer_stride = 0, layer_offset = 0, tail_x = 0, tail_y = 0, tail_bytes = 0;
    uint32_t base_level = 0, faces = 0;
    bool in_tail = false, srgb = false;
    auto operator<=>(const CubeKey&) const = default;
};

CubeKey cube_key(const ShaderResource& cube, uint32_t faces) {
    return {.address = cube.gpu_addr,
            .captured = reinterpret_cast<uintptr_t>(cube.host_data),
            .size = cube.width,
            .format = static_cast<uint32_t>(cube.format),
            .channels = cube.num_components,
            .tile = cube.tile_mode,
            .levels = cube.declared_mip_levels,
            .row_pitch = cube.linear_row_pitch_bytes,
            .layer_stride = cube.layer_stride_bytes,
            .layer_offset = cube.layer_mip_offset_bytes,
            .tail_x = cube.mip_tail_x,
            .tail_y = cube.mip_tail_y,
            .tail_bytes = cube.mip_tail_bytes,
            .base_level = cube.mip_chain_base_level,
            .faces = faces,
            .in_tail = cube.in_mip_tail,
            .srgb = cube.srgb};
}

struct CachedCube {
    std::optional<LayeredSource> source;
    std::shared_ptr<const std::vector<uint8_t>> pixels;
    std::vector<uint8_t> metadata;
    prosper::host::GuestWriteWatch watch;
    uint64_t span = 0;
    uint64_t id = 0, version = 0;
    uint64_t last_use = 0;
};

struct CubeCache {
    std::mutex mutex;
    std::map<CubeKey, CachedCube> cubes;
    GuestCubeCacheStats stats;
    uint64_t uses = 0, ids = 0;
};

CubeCache& cube_cache() {
    static CubeCache cache;
    return cache;
}

constexpr uint64_t kCubeCacheBytes = uint64_t{256} << 20;

// The oldest go first; `keep` is the one in use.
void trim(CubeCache& cache, const CachedCube* keep) {
    while (cache.stats.bytes > kCubeCacheBytes && cache.cubes.size() > 1u) {
        auto oldest = cache.cubes.end();
        for (auto it = cache.cubes.begin(); it != cache.cubes.end(); ++it)
            if (&it->second != keep &&
                (oldest == cache.cubes.end() || it->second.last_use < oldest->second.last_use))
                oldest = it;
        if (oldest == cache.cubes.end()) return;
        cache.stats.bytes -= oldest->second.pixels ? oldest->second.pixels->size() : 0u;
        cache.cubes.erase(oldest);
    }
}

bool unchanged(const CachedCube& cached, uint64_t span) {
    if (!cached.pixels) return false;
    if (!cached.watch) return cached.span == span;
    switch (cached.watch.query()) {
        case prosper::host::GuestWriteWatchQuery::Unchanged: return true;
        case prosper::host::GuestWriteWatchQuery::Dirty: return false;
        case prosper::host::GuestWriteWatchQuery::Unknown: break;
    }
    return cached.span == span;
}

}   // namespace

GuestCube load_guest_cube(const ShaderResource& cube, uint64_t span,
                          bool (*can_sample_blocks)(VkFormat), bool array) {
    CubeCache& cache = cube_cache();
    const std::lock_guard<std::mutex> lock(cache.mutex);
    if (!cube.width || !cube.gpu_addr) {   // a null descriptor reads as zero
        static const auto nothing = std::make_shared<const std::vector<uint8_t>>(kFaces * 4u);
        return {.pixels = nothing, .size = 1u, .id = uint64_t{1} << 62, .version = 1u};
    }
    const uint32_t faces = array ? std::min(prosper::gpu::cube_faces(cube), kMostFaces) : kFaces;
    CachedCube& cached = cache.cubes[cube_key(cube, faces)];
    cached.last_use = ++cache.uses;
    if (!cached.source) cached.source = layered_source(cube, faces, can_sample_blocks);
    const LayeredSource& source = *cached.source;

    std::vector<uint8_t> metadata;
    size_t face_metadata_bytes = 0;
    // A block-compressed format has no metadata, and its clear texel is not one of ours.
    if (cube.compression_enabled && source.format.block == 1u) {
        face_metadata_bytes =
            static_cast<size_t>(prosper::gpu::gpu_capture_dcc_metadata_footprint(cube)) / kFaces;
        metadata.resize(face_metadata_bytes * faces);
        metadata.resize(copy_shader_dcc_metadata(cube, metadata.data(), metadata.size()));
    }

    const bool reused = !cube.host_data && unchanged(cached, span) && cached.metadata == metadata;
    if (reused) {
        ++cache.stats.reuses;
    } else {
        if (!cube.host_data) {
            // Armed before the read, so that a write during it is seen.
            if (!cached.watch)
                cached.watch =
                    prosper::host::GuestWriteWatch::create(source.base, source.bytes());
            if (cached.watch && !cached.watch.rearm()) cached.watch = {};
        }
        auto pixels =
            read_layers(cube, source, cleared_faces(cube, faces, metadata, face_metadata_bytes));
        ++cache.stats.loads;
        // The same bytes written again need no upload.
        if (!cached.pixels || *cached.pixels != *pixels) {
            cache.stats.bytes += pixels->size();
            cache.stats.bytes -= cached.pixels ? cached.pixels->size() : 0u;
            cached.pixels = std::move(pixels);
            ++cached.version;
        }
        cached.metadata = std::move(metadata);
        cached.span = span;
        // Apart from the numbers the decoder of the other textures gives out.
        if (!cached.id) cached.id = (uint64_t{1} << 62) | ++cache.ids;
    }
    GuestCube out{.pixels = cached.pixels,
                  .format = source.format.format,
                  .size = cube.width,
                  .levels = source.plan.level_count,
                  .faces = faces,
                  .id = cached.id,
                  .version = cached.version,
                  .reused = reused};
    trim(cache, &cached);
    return out;
}

GuestCubeCacheStats guest_cube_cache_stats() {
    CubeCache& cache = cube_cache();
    const std::lock_guard<std::mutex> lock(cache.mutex);
    return cache.stats;
}

}   // namespace prosper::frontend::submit_renderer
