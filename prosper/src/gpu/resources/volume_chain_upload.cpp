#include "gpu/resources/volume_chain_upload.hpp"

#include "gpu/texture/bc_decode.hpp"
#include "gpu/texture/tile.hpp"

namespace prosper::gpu {

namespace {

// The first level of the view, if image_base_level_view placed it in a slab-interleaved chain. The
// slabs are as many as this level needs.
TiledVolumeMipLayout interleaved_level(const ShaderResource& r, uint32_t bytes_per_texel) {
    if (!shader_resource_in_volume_chain(r) || r.mip_chain_bytes_per_block != bytes_per_texel)
        return {};
    return tiled_volume_mip_layout(r.mip_chain_element_width, r.mip_chain_element_height, r.depth,
                                   bytes_per_texel, r.tile_mode, r.mip_chain_max_level,
                                   r.mip_chain_base_level);
}

bool detile_chain_level(uint8_t* dst, const uint8_t* src, size_t src_bytes,
                        const MipChainLevel& level, uint32_t tile_mode, uint32_t bytes_per_texel) {
    if (level.volume.supported)
        return detile_volume_mip_level(dst, src, src_bytes, level.width, level.height, level.depth,
                                       tile_mode, bytes_per_texel, level.volume);
    return detile_volume_tail_level(dst, src, src_bytes, level.width, level.height, level.depth,
                                    tile_mode, bytes_per_texel, level.tail_x, level.tail_y);
}

} // namespace

size_t volume_source_bytes(const ShaderResource& r, uint32_t bytes_per_texel) {
    if (const auto chain = interleaved_level(r, bytes_per_texel); chain.supported)
        return chain.allocation_bytes;
    return tiled_volume_bytes(r.width, r.height, r.depth, r.tile_mode, bytes_per_texel);
}

ShaderResource blocks_as_texels(ShaderResource resource) {
    resource.width = (resource.width + 3u) / 4u;
    resource.height = (resource.height + 3u) / 4u;
    return resource;
}

bool volume_layout_applies(const ShaderResource& r, uint32_t bytes_per_texel) {
    return r.img_dim == 2u &&
           (r.depth > 1u || r.in_mip_tail || interleaved_level(r, bytes_per_texel).supported);
}

bool detile_volume_source(uint8_t* dst, const uint8_t* src, size_t src_bytes,
                          const ShaderResource& r, uint32_t bytes_per_texel) {
    if (r.in_mip_tail)
        return detile_volume_tail_level(dst, src, src_bytes, r.width, r.height, r.depth,
                                        r.tile_mode, bytes_per_texel, r.mip_tail_x, r.mip_tail_y);
    if (const auto chain = interleaved_level(r, bytes_per_texel); chain.supported)
        return detile_volume_mip_level(dst, src, src_bytes, r.width, r.height, r.depth, r.tile_mode,
                                       bytes_per_texel, chain);
    return detile_volume(dst, src, src_bytes, r.width, r.height, r.depth, r.tile_mode,
                         bytes_per_texel);
}

bool tile_volume_source(uint8_t* dst, size_t dst_bytes, const uint8_t* src, const ShaderResource& r,
                        uint32_t bytes_per_texel) {
    if (r.in_mip_tail)
        return tile_volume_tail_level(dst, dst_bytes, src, r.width, r.height, r.depth, r.tile_mode,
                                      bytes_per_texel, r.mip_tail_x, r.mip_tail_y);
    if (const auto chain = interleaved_level(r, bytes_per_texel); chain.supported)
        return tile_volume_mip_level(dst, dst_bytes, src, r.width, r.height, r.depth, r.tile_mode,
                                     bytes_per_texel, chain);
    return tile_volume(dst, dst_bytes, src, r.width, r.height, r.depth, r.tile_mode,
                       bytes_per_texel);
}

bool mip_chain_plan_is_volume(const MipChainPlan& plan) {
    if (!plan.valid || plan.levels.empty()) return false;
    if (plan.levels.size() != plan.level_count) return false;
    for (const MipChainLevel& level : plan.levels) {
        if (!level.depth || (!level.in_tail && !level.volume.supported)) return false;
    }
    return true;
}

bool volume_chain_backend_width_agrees(const MipChainPlan& plan, uint32_t guest_bytes_per_texel,
                                       uint64_t backend_bytes_per_texel, bool broadcast_r8) {
    if (!mip_chain_plan_is_volume(plan) || !guest_bytes_per_texel || !backend_bytes_per_texel)
        return false;
    if (broadcast_r8) return guest_bytes_per_texel == 1u && backend_bytes_per_texel == 4u;
    return guest_bytes_per_texel == backend_bytes_per_texel;
}

namespace {

// w*h*d texels at backend width, saturating instead of wrapping: a wrapped size would
// alias one level's staging onto another's.
bool level_backend_bytes(const MipChainLevel& level, uint64_t backend_bytes_per_texel,
                         uint64_t& out) {
    out = 0;
    if (!level.width || !level.height || !level.depth || !backend_bytes_per_texel) return false;
    // SIZE_MAX, not UINT64_MAX: every caller materializes these extents, so a size no
    // allocation can hold must refuse here rather than truncate a vector size below.
    uint64_t texels = level.width;
    if (level.height && texels <= SIZE_MAX / level.height)
        texels *= level.height;
    else
        return false;
    if (level.depth && texels <= SIZE_MAX / level.depth)
        texels *= level.depth;
    else
        return false;
    if (backend_bytes_per_texel && texels <= SIZE_MAX / backend_bytes_per_texel)
        texels *= backend_bytes_per_texel;
    else
        return false;
    out = texels;
    return true;
}

} // namespace

VolumeChainStaging volume_chain_staging_layout(const MipChainPlan& plan,
                                               uint64_t backend_bytes_per_texel,
                                               uint64_t alignment) {
    VolumeChainStaging out;
    if (!mip_chain_plan_is_volume(plan) || !backend_bytes_per_texel || !alignment) return out;
    out.offsets.assign(plan.level_count, 0);
    uint64_t offset = 0;
    for (uint32_t level = 0; level < plan.level_count; ++level) {
        uint64_t level_bytes = 0;
        if (!level_backend_bytes(plan.levels[level], backend_bytes_per_texel, level_bytes))
            return {};
        // Level zero opens the upload; every later level starts aligned.
        if (level) {
            if (offset > UINT64_MAX - alignment) return {};
            offset = (offset + alignment - 1u) / alignment * alignment;
            if (offset > SIZE_MAX - level_bytes) return {};
            out.offsets[level] = offset;
        }
        if (level_bytes > SIZE_MAX - offset) return {};
        offset += level_bytes;
    }
    out.total_bytes = offset;
    return out;
}

bool decode_volume_chain_level(uint8_t* rgba8, size_t rgba8_bytes, const MipChainPlan& plan,
                               uint32_t level, const uint8_t* allocation, size_t allocation_bytes,
                               uint32_t tile_mode, DataFormat format) {
    const uint32_t block_bytes = bc_block_bytes(format);
    if (!block_bytes || !mip_chain_plan_is_volume(plan) || level >= plan.level_count ||
        allocation_bytes < plan.allocation_bytes)
        return false;
    MipChainLevel blocks = plan.levels[level];
    const size_t slice_pixels = size_t{blocks.width} * blocks.height * 4u;
    if (rgba8_bytes != slice_pixels * blocks.depth) return false;
    const uint32_t width = blocks.width, height = blocks.height;
    blocks.width = (width + 3u) / 4u;
    blocks.height = (height + 3u) / 4u;
    const size_t slice = size_t{blocks.width} * blocks.height * block_bytes;
    std::vector<uint8_t> linear(slice * blocks.depth);
    if (!detile_chain_level(linear.data(), allocation, allocation_bytes, blocks, tile_mode,
                            block_bytes))
        return false;
    for (uint32_t z = 0; z < blocks.depth; ++z)
        if (!bc_decode_surface(rgba8 + slice_pixels * z, linear.data() + slice * z, slice, width,
                               height, format))
            return false;
    return true;
}

bool upload_volume_chain_levels(const MipChainPlan& plan, const uint8_t* allocation_base,
                                size_t allocation_bytes, uint32_t tile_mode,
                                uint32_t guest_bytes_per_texel, uint64_t backend_bytes_per_texel,
                                bool broadcast_r8, uint8_t* upload, size_t upload_bytes,
                                const uint64_t* staging_offsets, size_t staging_count) {
    if (!mip_chain_plan_is_volume(plan) || !allocation_base || !upload || !staging_offsets ||
        staging_count != plan.level_count)
        return false;
    // The detiler zero-fills short reads and reports success, so a truncated source must
    // refuse here, before any level is read: zeros baked in as texels are silent wrong
    // content. Production passes the plan's own span, readability-probed before upload.
    if (allocation_bytes < plan.allocation_bytes) return false;
    // The only conversions this file models: identity, and the single-level R8 broadcast.
    const bool native = !broadcast_r8 && guest_bytes_per_texel == backend_bytes_per_texel;
    const bool r8_broadcast =
        broadcast_r8 && guest_bytes_per_texel == 1u && backend_bytes_per_texel == 4u;
    if (!native && !r8_broadcast) return false;
    // Pass 1: validate every level before writing any. Offsets must fit the destination
    // and run monotonically past level zero (whose bytes open the upload) without
    // overlapping; no level can hold more bytes than the allocation it is read from.
    uint64_t prior_end = 0;
    if (!level_backend_bytes(plan.levels[0], backend_bytes_per_texel, prior_end)) return false;
    for (uint32_t level = 1; level < plan.level_count; ++level) {
        const MipChainLevel& source = plan.levels[level];
        uint64_t level_bytes = 0, linear_bytes = 0;
        if (!level_backend_bytes(source, backend_bytes_per_texel, level_bytes) ||
            !level_backend_bytes(source, guest_bytes_per_texel, linear_bytes))
            return false;
        if (linear_bytes > plan.allocation_bytes) return false;
        if (staging_offsets[level] > upload_bytes ||
            level_bytes > upload_bytes - staging_offsets[level])
            return false;
        if (staging_offsets[level] < prior_end) return false;
        if (level_bytes > UINT64_MAX - staging_offsets[level]) return false;
        prior_end = staging_offsets[level] + level_bytes;
    }
    // Pass 2: write. Native levels detile straight into their staging region (mirroring
    // the 2D uploader); broadcast levels detile into a scratch extent sized by the GUEST
    // width, so the conversion reads exactly what detile wrote. A detile failure here
    // returns false: unreachable while the plan and the detiler agree on fit (same
    // derivation both directions; the overrun arm pins detile's side), and fail-visible
    // regardless.
    for (uint32_t level = 1; level < plan.level_count; ++level) {
        const MipChainLevel& source = plan.levels[level];
        uint8_t* destination = upload + staging_offsets[level];
        if (native) {
            if (!detile_chain_level(destination, allocation_base, allocation_bytes, source,
                                    tile_mode, guest_bytes_per_texel))
                return false;
        } else {
            uint64_t linear_bytes = 0;
            if (!level_backend_bytes(source, guest_bytes_per_texel, linear_bytes)) return false;
            std::vector<uint8_t> linear(static_cast<size_t>(linear_bytes), 0);
            if (!detile_chain_level(linear.data(), allocation_base, allocation_bytes, source,
                                    tile_mode, guest_bytes_per_texel))
                return false;
            const size_t texels = static_cast<size_t>(linear_bytes);
            for (size_t t = 0; t < texels; ++t) {
                const uint8_t v = linear[t];
                destination[t * 4u + 0] = v;
                destination[t * 4u + 1] = v;
                destination[t * 4u + 2] = v;
                destination[t * 4u + 3] = v;
            }
        }
    }
    return true;
}

} // namespace prosper::gpu
