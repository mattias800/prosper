// compute_image_key_diff.hpp -- where two cache keys of one address differ, for the borrow census.
#pragma once
#include "shared/compute/compute_image_borrow_census.hpp"
#include "shared/compute/compute_image_cache_key.hpp"

#include <cstdint>

namespace prosper::frontend {

// Which fields two same-address cache keys disagree on, as a bitmask over ComputeImageKeyField.
// #3307: a borrow that finds nothing under its key needs to say whether a producer is absent or
// merely keyed differently, and only a field-by-field comparison can. Diagnostic only -- the key's
// own `operator==` remains the identity used by the cache.
//
// `gpu_addr` is deliberately absent: it is the predicate that selects which entries are compared at
// all, so it can never differ among them.
inline uint32_t compute_image_key_field_diff_mask(const ComputeImageCacheKey& a,
                                                  const ComputeImageCacheKey& b) {
    using Field = ComputeImageKeyField;
    uint32_t mask = 0;
    const auto note = [&](Field field, bool differs) {
        if (differs) mask |= 1u << static_cast<uint32_t>(field);
    };
    note(Field::HostData, a.host_data != b.host_data);
    note(Field::GuestBytes, a.guest_bytes != b.guest_bytes);
    note(Field::ResourceBytes, a.resource_bytes != b.resource_bytes);
    note(Field::Width, a.width != b.width);
    note(Field::Height, a.height != b.height);
    note(Field::Depth, a.depth != b.depth);
    note(Field::Format, a.format != b.format);
    note(Field::Components, a.components != b.components);
    note(Field::TileMode, a.tile_mode != b.tile_mode);
    note(Field::ImgDim, a.img_dim != b.img_dim);
    note(Field::LinearRowPitch, a.linear_row_pitch != b.linear_row_pitch);
    note(Field::LayerStride, a.layer_stride != b.layer_stride);
    note(Field::LayerMipOffset, a.layer_mip_offset != b.layer_mip_offset);
    note(Field::MipTailOffset, a.mip_tail_offset != b.mip_tail_offset);
    note(Field::MipTailBytes, a.mip_tail_bytes != b.mip_tail_bytes);
    note(Field::MipTailX, a.mip_tail_x != b.mip_tail_x);
    note(Field::MipTailY, a.mip_tail_y != b.mip_tail_y);
    note(Field::VkFormat, a.vk_format != b.vk_format);
    note(Field::Storage, a.storage != b.storage);
    note(Field::InMipTail, a.in_mip_tail != b.in_mip_tail);
    note(Field::Srgb, a.srgb != b.srgb);
    note(Field::DepthCompare, a.depth_compare != b.depth_compare);
    note(Field::MipLevels, a.mip_levels != b.mip_levels);
    note(Field::CubeCompatible, a.cube_compatible != b.cube_compatible);
    return mask;
}

}   // namespace prosper::frontend
