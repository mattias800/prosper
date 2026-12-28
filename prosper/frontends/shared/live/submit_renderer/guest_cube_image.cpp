#include "shared/live/submit_renderer/guest_cube_image.hpp"

#include "gpu/resources/cube_sampling.hpp"
#include "gpu/resources/linear_row_pitch.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/texture/bc_decode.hpp"
#include "gpu/texture/tile.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "shared/live/live_renderer.hpp"
#include "shared/live/submit_renderer/guest_mip_levels.hpp"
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

struct CubeFormat {
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    uint32_t block = 1;   // 4 where the image keeps the game's blocks
    uint32_t guest_element_bytes = 0;   // of a texel, or of a block of a block-compressed format
    uint32_t image_element_bytes = 4;   // the same of the image
    bool decode_blocks = false;   // this device cannot sample them
};

// One face as the 2D texture that it is.
ShaderResource face_of(const ShaderResource& cube) {
    ShaderResource face = cube;
    face.img_dim = 1u;
    face.depth = 1u;
    if (!cube.in_mip_tail) face.gpu_addr += cube.layer_mip_offset_bytes;
    face.layer_stride_bytes = 0;
    face.layer_mip_offset_bytes = 0;
    face.compression_enabled = false;
    face.metadata_addr = 0;
    return face;
}

CubeFormat cube_format(const ShaderResource& face, bool (*can_sample_blocks)(VkFormat)) {
    CubeFormat out;
    if (const uint32_t block_bytes = prosper::gpu::bc_block_bytes(face.format)) {
        out.guest_element_bytes = block_bytes;
        const auto native = static_cast<VkFormat>(native_bc_sampled_format(face, true));
        out.decode_blocks = native == VK_FORMAT_UNDEFINED || !can_sample_blocks(native);
        if (!out.decode_blocks) {
            out.format = native;
            out.block = 4;
            out.image_element_bytes = block_bytes;
        }
        return out;
    }
    out.guest_element_bytes = guest_texel_bytes(face);
    // The sRGB view of the image is made from the resource's own flag.
    ShaderResource plain = face;
    plain.srgb = false;
    const VkFormat native = native_texel_format(plain);
    if (native != VK_FORMAT_UNDEFINED) out.format = native;
    out.image_element_bytes = color_texel_bytes(out.format);
    return out;
}

// Where the levels of a face are, or only the selected one where the others cannot be placed.
MipChainPlan face_levels(const ShaderResource& face) {
    const uint32_t block_bytes = prosper::gpu::bc_block_bytes(face.format);
    MipChainPlan plan = block_bytes
                            ? prosper::gpu::shader_resource_block_mip_chain_plan(face, block_bytes)
                            : prosper::gpu::shader_resource_mip_chain_plan(face);
    if (plan.valid) return plan;
    if (face.declared_mip_levels > 1u) {
        static std::mutex mutex;
        static std::set<uint64_t> reported;
        const std::lock_guard<std::mutex> lock(mutex);
        if (reported.size() < 32u && reported.insert(face.gpu_addr).second)
            std::fprintf(
                stderr,
                "[cube] 0x%llx %ux%u format=%u tile=%u: only the first of %u levels can be "
                "placed, so every read gets that one\n",
                static_cast<unsigned long long>(face.gpu_addr), face.width, face.height,
                static_cast<unsigned>(face.format), face.tile_mode, face.declared_mip_levels);
    }
    const uint32_t block = block_bytes ? 4u : 1u;
    const uint32_t width = (face.width + block - 1u) / block;
    const uint32_t height = (face.height + block - 1u) / block;
    const uint32_t bytes = block_bytes ? block_bytes : guest_texel_bytes(face);
    MipChainLevel level;
    level.width = face.width;
    level.height = face.height;
    level.in_tail = face.in_mip_tail;
    level.tail_x = face.mip_tail_x;
    level.tail_y = face.mip_tail_y;
    level.tail_block_bytes = face.mip_tail_bytes;
    level.byte_size =
        prosper::gpu::tile_mode_is_tiled(face.tile_mode)
            ? prosper::gpu::tiled_elements_bytes(width, height, bytes, face.tile_mode)
            : size_t{prosper::gpu::resolved_linear_row_pitch(face, width, bytes)} * height;
    plan = {};
    plan.levels.push_back(level);
    plan.level_count = 1u;
    plan.allocation_bytes = level.in_tail ? level.tail_block_bytes : level.byte_size;
    return plan;
}

struct CubeSource {
    ShaderResource face;
    CubeFormat format;
    MipChainPlan plan;
    uint64_t face_base = 0;   // where the first face's levels start
    uint64_t face_stride = 0;
    uint32_t faces = kFaces;   // of all cubes
    uint64_t bytes() const { return face_stride * (faces - 1u) + plan.allocation_bytes; }
};

CubeSource cube_source(const ShaderResource& cube, uint32_t faces,
                       bool (*can_sample_blocks)(VkFormat)) {
    CubeSource out;
    out.faces = faces;
    out.face = face_of(cube);
    out.format = cube_format(out.face, can_sample_blocks);
    out.plan = face_levels(out.face);
    out.face_base = out.face.gpu_addr - out.plan.levels[0].byte_offset;
    out.face_stride = cube.layer_stride_bytes ? cube.layer_stride_bytes : out.plan.allocation_bytes;
    return out;
}

size_t level_bytes(const MipChainLevel& level, uint32_t block, uint32_t element_bytes) {
    const size_t width = (level.width + block - 1u) / block;
    const size_t height = (level.height + block - 1u) / block;
    return width * height * element_bytes;
}

// The levels of one face in the guest's elements, one after the other.
std::vector<uint8_t> read_face(const ShaderResource& cube, const CubeSource& source,
                               uint32_t face_index) {
    const uint32_t block = prosper::gpu::bc_block_bytes(source.face.format) ? 4u : 1u;
    const uint32_t element = source.format.guest_element_bytes;
    size_t bytes = 0;
    for (const MipChainLevel& level : source.plan.levels)
        bytes += level_bytes(level, block, element);
    std::vector<uint8_t> texels(bytes);
    const uint64_t base = source.face_base + source.face_stride * face_index;
    if (prosper::gpu::tile_mode_is_tiled(cube.tile_mode)) {
        read_guest_mip_levels(cube, source.plan, base, block, element, texels);
        return texels;
    }
    const uint32_t width = (source.face.width + block - 1u) / block;
    const uint32_t height = (source.face.height + block - 1u) / block;
    const size_t row = size_t{width} * element;
    const size_t pitch = prosper::gpu::resolved_linear_row_pitch(source.face, width, element);
    for (uint32_t y = 0; y < height; ++y)
        (void)copy_shader_resource(cube, texels.data() + y * row, base + y * pitch, row);
    return texels;
}

// The guest's texels in the form the image keeps them.
void convert_level(const CubeSource& source, const MipChainLevel& level, const uint8_t* in,
                   size_t in_bytes, uint8_t* out, size_t out_bytes) {
    if (source.format.decode_blocks) {
        prosper::gpu::bc_decode_surface(out, in, in_bytes, level.width, level.height,
                                        source.face.format);
        return;
    }
    std::memcpy(out, in, std::min(in_bytes, out_bytes));
}

using ClearColour = std::array<uint8_t, 4>;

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

std::shared_ptr<const std::vector<uint8_t>>
read_cube(const ShaderResource& cube, const CubeSource& source,
          const std::vector<std::optional<ClearColour>>& cleared) {
    const CubeFormat& format = source.format;
    size_t face_bytes = 0;
    for (const MipChainLevel& level : source.plan.levels)
        face_bytes += level_bytes(level, format.block, format.image_element_bytes);
    std::vector<uint8_t> pixels(face_bytes * source.faces);
    const uint32_t block = prosper::gpu::bc_block_bytes(source.face.format) ? 4u : 1u;
    for (uint32_t face = 0; face < source.faces; ++face) {
        if (cleared[face]) {
            size_t out = 0;
            for (const MipChainLevel& level : source.plan.levels) {
                std::vector<uint8_t> texels(
                    level_bytes(level, format.block, format.image_element_bytes));
                fill_cleared_native_texels(format.format, *cleared[face], texels);
                std::ranges::copy(texels, pixels.begin() +
                                              static_cast<ptrdiff_t>(out + face * texels.size()));
                out += texels.size() * source.faces;
            }
            continue;
        }
        const std::vector<uint8_t> guest = read_face(cube, source, face);
        size_t in = 0, out = 0;
        for (const MipChainLevel& level : source.plan.levels) {
            const size_t in_bytes = level_bytes(level, block, format.guest_element_bytes);
            const size_t out_bytes = level_bytes(level, format.block, format.image_element_bytes);
            convert_level(source, level, guest.data() + in, in_bytes,
                          pixels.data() + out + face * out_bytes, out_bytes);
            in += in_bytes;
            out += out_bytes * source.faces;
        }
    }
    return std::make_shared<const std::vector<uint8_t>>(std::move(pixels));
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
    std::optional<CubeSource> source;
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
    if (!cached.source) cached.source = cube_source(cube, faces, can_sample_blocks);
    const CubeSource& source = *cached.source;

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
                    prosper::host::GuestWriteWatch::create(source.face_base, source.bytes());
            if (cached.watch && !cached.watch.rearm()) cached.watch = {};
        }
        auto pixels =
            read_cube(cube, source, cleared_faces(cube, faces, metadata, face_metadata_bytes));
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
