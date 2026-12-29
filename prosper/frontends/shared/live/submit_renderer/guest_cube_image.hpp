#pragma once
// A draw's colour cube (gpu/resources/cube_sampling.hpp), or an array of them: all six faces of
// each with the game's own levels,
// in the game's own texels or blocks, for a real cube image.
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::frontend::submit_renderer {

struct GuestCube {
    std::shared_ptr<const std::vector<uint8_t>> pixels;   // per level the faces, tightly packed
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    uint32_t size = 0, levels = 1;
    uint32_t faces = 6;   // of all cubes
    uint64_t id = 0, version = 0;   // the version changes with the pixels
    bool reused = false;   // guest memory was not read this time
};

// `span` changes when guest memory may have changed within a submission; where pages cannot be
// watched, a cube is read once per span. `can_sample_blocks` says whether the device samples a
// block-compressed format; blocks of the others are decoded. `array`: every cube of an array, not
// only the first.
GuestCube load_guest_cube(const prosper::gpu::ShaderResource& cube, uint64_t span,
                          bool (*can_sample_blocks)(VkFormat), bool array = false);

// The cube as the texture of a draw. `array` is what the shader declares.
template <class Texture>
void bind_guest_cube(const GuestCube& cube, bool srgb, bool array, Texture& out) {
    out.tex_rgba = cube.pixels->data();
    out.tex_rgba_owner = cube.pixels;
    out.tex_byte_size = cube.pixels->size();
    out.texture_format = cube.format;
    out.uploaded_mip_levels = out.declared_mip_levels = cube.levels;
    out.tw = out.th = cube.size;
    out.td = 1u;
    out.img_dim = 3u;
    out.sample_count = cube.faces;   // layers
    out.guest_array = array;
    out.srgb = srgb;
    out.persistent_texture_id = cube.id;
    out.persistent_texture_version = cube.version;
}

// How the descriptors ask for a texture to be sampled: filters, addressing, levels and channel order.
template <class Texture>
void copy_sampler_state(const prosper::gpu::ShaderResource& r, Texture& out) {
    out.mag_filter = r.mag_filter;
    out.min_filter = r.min_filter;
    out.mip_filter = r.mip_filter;
    std::copy(std::begin(r.addr_uvw), std::end(r.addr_uvw), std::begin(out.addr_uvw));
    out.border_color_type = r.border_color_type;
    out.min_lod = r.min_lod;
    out.max_lod = r.max_lod;
    out.lod_bias = r.lod_bias;
    out.max_aniso_ratio = r.max_aniso_ratio;
    std::copy(std::begin(r.swizzle), std::end(r.swizzle), std::begin(out.swizzle));
}

struct GuestCubeCacheStats {
    uint64_t loads = 0;   // faces were read and detiled
    uint64_t reuses = 0;
    uint64_t bytes = 0;   // held now
};
GuestCubeCacheStats guest_cube_cache_stats();

}   // namespace prosper::frontend::submit_renderer
