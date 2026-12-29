#pragma once
// Where a texel of an atomic image is in its guest bytes, and for a layout without an equation the
// staging EXTENTS for an R32_UINT or R32G32_UINT StorageImage lowered to a linear atomic SSBO (#2265's transform,
// extracted by #3195 so the extent contract can be stated and tested).
//
// Two byte counts live here, and confusing them is the failure this header exists to prevent:
//
//   * `linear_bytes` -- LOGICAL. Tightly packed w*h*layers*texel, the shape the shader indexes and the
//     size of the host staging buffer when it is not in guest order (`buffer_bytes`).
//   * `slice_bytes` / `guest_bytes` -- PHYSICAL. What the guest surface actually occupies. A tiled
//     slice is padded up to whole micro-tiles, so it is strictly LARGER than the logical w*h*4:
//     measured for Sonic Racing: CrossWorlds' (3840, 2160, bpe 4, tile 27), physical 33,423,360
//     against logical 33,177,600, a 245,760-byte difference. `tiled_mip_chain_bytes` -- documented
//     as the array slice stride -- returns the same 33,423,360, so the two candidate strides agree
//     and the slice needs no further alignment.
//
// `guest_bytes` is the extent every guest-side question must be asked with: the readability probe
// before staging, the bound handed to `resource_bytes_for`, and the write-back notification. Using
// the logical extent there would under-bound the probe by exactly that padding, and the per-layer
// detile -- which steps `slice_bytes` per layer -- would then walk past the region proven readable.
//
// #3195 was filed against a ternary that appeared to make a distinction here and did not
// (`atomic_image ? resource_bytes_for(r, guest_bytes) : resource_bytes_for(r, guest_bytes)`). The
// history says the arms converged when the NON-atomic arm adopted the bounded call in
// "gpu: honor scalar buffer descriptor bounds"; the atomic arm has never changed. Nothing was
// dropped -- but the invariant that made the ternary redundant, that `guest_bytes` already carries
// the PHYSICAL extent by the time the source pointer is taken, was an unnamed local expression no
// test could reach. It is named and tested here so a future "restoration" of that distinction
// reddens instead of silently under-bounding the probe.
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

namespace prosper::gpu {

// Where a texel of a tiled image is in its guest bytes, for a shader that finds it by itself and so
// works on the guest's own bytes: in place, or on a copy that nobody has to untile. In texels.
struct GuestTexelLayout {
    // Bit k of the position in its block is the parity of the coordinates, packed `coordinate_bits`
    // apart, under mask[k].
    std::array<uint32_t, 16> mask{};
    uint32_t mask_count = 0, coordinate_bits = 16;
    uint32_t block_width_log2 = 0, block_height_log2 = 0, block_depth_log2 = 0;
    uint32_t blocks_x = 0, blocks_y = 0;
    uint32_t layer_texels = 0;   // from one array layer to the next; 0 when z is within the blocks
};

// Nothing for rows one after another, whose index is the linear one, nor for a layout without an
// equation, which is staged in linear order. A level within a mip tail is staged too, so that writing
// it back leaves the other levels of its block alone.
inline std::optional<GuestTexelLayout> atomic_image_guest_layout(const ShaderResource& resource) {
    if (!resource.tile_mode || resource.in_mip_tail ||
        !shader_resource_supports_atomic_image_buffer(resource))
        return {};
    const uint32_t texel = shader_resource_atomic_texel_bytes(resource);
    const bool volume = resource.img_dim == 2u;
    std::array<uint32_t, 16> equation{};
    uint32_t bw = 0, bh = 0, bd = 1, bits = 16;
    GuestTexelLayout layout;
    if (volume ? !tile_volume_word_equation(resource.tile_mode, texel, equation, bw, bh, bd, bits)
               : !tile64_word_equation(resource.tile_mode, texel, equation, bw, bh)) {
        if (volume ||
            !tile_plane_standard_equation(resource.tile_mode, texel, equation, bw, bh, bits))
            return {};
        layout.coordinate_bits = 8;
    }
    if (volume) layout.coordinate_bits = 8;
    if (!std::has_single_bit(bw) || !std::has_single_bit(bh) || !std::has_single_bit(bd)) return {};
    const auto texel_bits = static_cast<uint32_t>(std::countr_zero(texel));
    for (uint32_t bit = 0; bit < texel_bits; ++bit)
        if (equation[bit]) return {};
    layout.mask_count = bits - texel_bits;
    std::copy_n(equation.begin() + texel_bits, layout.mask_count, layout.mask.begin());
    layout.block_width_log2 = static_cast<uint32_t>(std::countr_zero(bw));
    layout.block_height_log2 = static_cast<uint32_t>(std::countr_zero(bh));
    layout.block_depth_log2 = static_cast<uint32_t>(std::countr_zero(bd));
    layout.blocks_x = (resource.width + bw - 1) / bw;
    layout.blocks_y = (resource.height + bh - 1) / bh;
    if (resource.img_dim == 5u)
        layout.layer_texels = (layout.blocks_x * layout.blocks_y) << layout.mask_count;
    return layout;
}

struct AtomicImageStagingExtents {
    uint32_t layers      = 1;   // array layers staged (1 for a plain 2D view)
    size_t slice_bytes =
        0;   // PHYSICAL guest bytes per layer, padding included; 0 for a tiled volume
    size_t guest_bytes = 0;   // the guest footprint to prove readable
    uint64_t linear_bytes = 0;   // LOGICAL w*h*layers*texel -- the tightly packed staging buffer
    bool guest_order = false;   // the shader's buffer holds the guest bytes as they are
    uint64_t buffer_bytes() const { return guest_order ? guest_bytes : linear_bytes; }
    bool     valid       = false;
};

// Extents for a resource that has already passed `shader_resource_supports_atomic_image_buffer`.
// `valid` is false for a layout the staging transform cannot express: a logical or physical extent
// that does not fit the 32-bit guest-readability probe, an empty footprint, or a linear surface
// whose declared row pitch is narrower than one tight row (which would make the row-copy source
// stride shorter than the destination and read the surface skewed).
inline AtomicImageStagingExtents atomic_image_staging_extents(const ShaderResource& resource) {
    AtomicImageStagingExtents e;
    const uint32_t texel_bytes = shader_resource_atomic_texel_bytes(resource);
    e.layers = shader_resource_atomic_image_layers(resource);
    e.linear_bytes =
        static_cast<uint64_t>(resource.width) * resource.height * e.layers * texel_bytes;
    const size_t tight_pitch = static_cast<size_t>(resource.width) * texel_bytes;
    // The slices of a tiled volume share its swizzle, so they have no stride of their own.
    const bool tiled_volume = resource.img_dim == 2u && resource.tile_mode;
    // In a mip tail, a layer's block; the layers of a chain are the whole chain apart.
    const size_t tail_stride =
        resource.layer_stride_bytes ? resource.layer_stride_bytes : resource.mip_tail_bytes;
    e.slice_bytes = tiled_volume           ? 0
                    : resource.in_mip_tail ? tail_stride
                    : resource.tile_mode
                        ? tiled_surface_bytes(resource.width, resource.height, resource.tile_mode,
                                              0, texel_bytes)
                        : (resource.linear_row_pitch_bytes
                               ? static_cast<size_t>(resource.linear_row_pitch_bytes)
                               : tight_pitch) *
                              resource.height;
    e.guest_bytes = tiled_volume
                        ? tiled_volume_bytes(resource.width, resource.height, resource.depth,
                                             resource.tile_mode, texel_bytes)
                    : resource.in_mip_tail
                        ? e.slice_bytes * (e.layers - 1) + resource.mip_tail_bytes
                        : e.slice_bytes * e.layers;
    e.valid = !(e.linear_bytes > UINT32_MAX ||
                (!resource.tile_mode && resource.linear_row_pitch_bytes &&
                 resource.linear_row_pitch_bytes < tight_pitch) ||
                (resource.in_mip_tail &&
                 (!resource.mip_tail_bytes || e.slice_bytes < resource.mip_tail_bytes)) ||
                !e.guest_bytes || e.guest_bytes > UINT32_MAX);
    e.guest_order = resource.tile_mode ? atomic_image_guest_layout(resource).has_value()
                                       : e.guest_bytes == e.linear_bytes;
    return e;
}

namespace detail {
// `layer(linear, guest)` for each layer, `row(linear, guest, bytes)` for each row of a linear one.
// The layers of a 2D_ARRAY are independently tiled 2D surfaces at the physical stride, tightly
// packed on the linear side: the volume swizzle would give plausible garbage for them.
template <typename Layer, typename Row>
void for_each_atomic_image_part(const ShaderResource& resource, const AtomicImageStagingExtents& e,
                                const Layer& layer, const Row& row) {
    const size_t tight_pitch =
        static_cast<size_t>(resource.width) * shader_resource_atomic_texel_bytes(resource);
    const size_t guest_pitch =
        resource.linear_row_pitch_bytes ? resource.linear_row_pitch_bytes : tight_pitch;
    for (size_t z = 0; z < e.layers; ++z) {
        const size_t linear = z * tight_pitch * resource.height, guest = z * e.slice_bytes;
        if (resource.tile_mode) {
            layer(linear, guest);
            continue;
        }
        for (size_t y = 0; y < resource.height; ++y)
            row(linear + y * tight_pitch, guest + y * guest_pitch, tight_pitch);
    }
}
}   // namespace detail

// Guest bytes to the buffer the shader indexes. `e` is this resource's own and valid.
inline bool detile_atomic_image(uint8_t* linear, const uint8_t* guest,
                                const ShaderResource& resource,
                                const AtomicImageStagingExtents& e) {
    const uint32_t texel_bytes = shader_resource_atomic_texel_bytes(resource);
    if (e.guest_order) {
        std::memcpy(linear, guest, e.guest_bytes);
        return true;
    }
    if (resource.img_dim == 2u && resource.tile_mode)
        return detile_volume(linear, guest, e.guest_bytes, resource.width, resource.height,
                             resource.depth, resource.tile_mode, texel_bytes);
    detail::for_each_atomic_image_part(
        resource, e,
        [&](size_t to, size_t from) {
            if (resource.in_mip_tail) {
                detile_surface_level(linear + to, guest + from, resource.mip_tail_bytes,
                                     resource.width, resource.height, resource.tile_mode,
                                     texel_bytes, resource.mip_tail_x, resource.mip_tail_y);
                return;
            }
            detile_surface(linear + to, guest + from, resource.width, resource.height,
                           resource.tile_mode, 0, texel_bytes);
        },
        [&](size_t to, size_t from, size_t bytes) {
            std::memcpy(linear + to, guest + from, bytes);
        });
    return true;
}

// The way back. Padding keeps the bytes `linear` was seeded with, or its own in linear order.
inline bool tile_atomic_image(uint8_t* guest, const uint8_t* linear, const ShaderResource& resource,
                              const AtomicImageStagingExtents& e) {
    const uint32_t texel_bytes = shader_resource_atomic_texel_bytes(resource);
    if (e.guest_order) {
        std::memcpy(guest, linear, e.guest_bytes);
        return true;
    }
    if (resource.img_dim == 2u && resource.tile_mode)
        return tile_volume(guest, e.guest_bytes, linear, resource.width, resource.height,
                           resource.depth, resource.tile_mode, texel_bytes);
    detail::for_each_atomic_image_part(
        resource, e,
        [&](size_t from, size_t to) {
            if (resource.in_mip_tail) {
                tile_surface_level(guest + to, resource.mip_tail_bytes, linear + from,
                                   resource.width, resource.height, resource.tile_mode, texel_bytes,
                                   resource.mip_tail_x, resource.mip_tail_y);
                return;
            }
            tile_surface(guest + to, linear + from, resource.width, resource.height,
                         resource.tile_mode, 0, texel_bytes);
        },
        [&](size_t from, size_t to, size_t bytes) {
            std::memcpy(guest + to, linear + from, bytes);
        });
    return true;
}

} // namespace prosper::gpu
