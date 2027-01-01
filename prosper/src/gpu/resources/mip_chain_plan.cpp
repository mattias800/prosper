#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/recompiler/compiler_resource_access.hpp"
#include "gpu/resources/cube_sampling.hpp"

#include "gpu/texture/bc_decode.hpp"
#include "gpu/texture/tile.hpp"

#include <algorithm>
#include <bit>

namespace prosper::gpu {

uint32_t full_mip_chain_levels(uint32_t width, uint32_t height) {
    if (!width || !height) return 0;
    uint32_t levels = 1;
    for (uint32_t extent = std::max(width, height); extent > 1u; extent >>= 1) ++levels;
    return levels;
}

uint32_t full_volume_mip_chain_levels(uint32_t width, uint32_t height, uint32_t depth) {
    if (!width || !height || !depth) return 0;
    uint32_t levels = 1;
    for (uint32_t extent = std::max(std::max(width, height), depth); extent > 1u; extent >>= 1)
        ++levels;
    return levels;
}

// Sampled chain uploads reproduce native identity and the proven volume-tail R8 broadcast.
// Other conversions (FP16 and packed volumes, BCn decode and depth views) remain
// unsupported: every level must undergo the same conversion as the selected level.
//
// IF YOU WIDEN THIS LIST, read `live_compute.cpp`'s conversion cascade first. This whitelist picks
// the level COUNT; a separate branch condition there does the copying, and only that branch can
// write levels 1..N-1. Adding a format here that the branch does not take would otherwise leave
// those levels as whatever the staging allocation held. That case is caught -- the cascade ends in
// a drift detector that declines instead of uploading it -- so the failure is a declined dispatch,
// not corrupt texels; but the fix is to teach the cascade, not to widen only this list. The two are
// deliberately NOT collapsed: this function has callers (the emitter, the compile key) that have no
// BoundImage, no reflected descriptor and no live target, so the count must stay derivable from the
// descriptor alone.
bool sampled_mip_chain_format_supported(DataFormat format, uint32_t components, bool volume_chain) {
    components = components ? components : 1u;
    switch (format) {
        case DataFormat::Float32:
            return components == 1 || components == 2 || components == 4;
        case DataFormat::Float16:
            // The graphics side admits a volume by this same answer, and has no volume chain of
            // half floats or of the packed formats below.
            return !volume_chain && (components == 1 || components == 2 || components == 4);
        case DataFormat::Uint32:
        case DataFormat::Uint16:
        case DataFormat::Unorm16:
        case DataFormat::Uint8:
            return components == 1 || components == 2 || components == 4;
        case DataFormat::Unorm8: return components == 1 || components == 2 || components == 4;
        case DataFormat::Unorm5_6_5:
        case DataFormat::Float10_11_11: return !volume_chain && components == 3;
        case DataFormat::Unorm2_10_10_10:
        case DataFormat::Uint2_10_10_10: return !volume_chain && components == 4;
        default:
            return false;
    }
}

namespace {

// A 2D array of several layers, each with its own chain. A cube is an array of its faces.
bool array_of_chains(const ShaderResource& resource) {
    return resource.layer_stride_bytes &&
           ((resource.img_dim == 5u && resource.depth > 1u) || draw_samples_cube_image(resource));
}

MipChainPlan array_chain_plan(const ShaderResource& resource) {
    if (resource.compression_enabled || resource.metadata_addr) return {};
    const ShaderResource layer = shader_resource_layer(resource, 0);
    const uint32_t block_bytes = bc_block_bytes(resource.format);
    MipChainPlan plan = block_bytes ? shader_resource_block_mip_chain_plan(layer, block_bytes)
                                    : shader_resource_mip_chain_plan(layer);
    if (!plan.valid || plan.allocation_bytes > resource.layer_stride_bytes) return {};
    // The two descriptions of where the selected level lies in a layer must be one.
    if (!resource.in_mip_tail && plan.levels[0].byte_offset != resource.layer_mip_offset_bytes)
        return {};
    plan.layers = resource.img_dim == 3u ? cube_faces(resource) : resource.depth;
    plan.layer_bytes = plan.allocation_bytes;
    plan.allocation_bytes += uint64_t{resource.layer_stride_bytes} * (plan.layers - 1u);
    return plan;
}

// Everything that decides whether the compute backend materializes a chain EXCEPT where the bytes
// come from. Kept in one place so the level count, the allocation span the capture writer owns, and
// the backend's own bounds check cannot drift apart.
MipChainPlan compute_chain_plan(const ShaderResource& resource) {
    // Cheapest possible rejection first. This runs per resource on the compile-key path, which runs
    // for every dispatch, and almost every texture declares a single level -- so the common answer
    // must not reach the plan's allocation arithmetic.
    if (resource.declared_mip_levels < 2u || resource.cls != ResourceClass::Texture) return {};
    if (resource.depth_compare) return {};
    if (const uint32_t block_bytes = bc_block_bytes(resource.format)) {
        // The device samples the blocks themselves. No volume of them has more than its first level.
        if (resource.img_dim == 2u || block_bytes != resource.mip_chain_bytes_per_block) return {};
        return array_of_chains(resource)
                   ? array_chain_plan(resource)
                   : shader_resource_block_mip_chain_plan(resource, block_bytes);
    }
    const uint32_t components = resource.num_components ? resource.num_components : 1u;
    // View admission and materialization share format eligibility (#5019). Geometry alone
    // cannot admit a chain: unsupported formats would silently retain only level zero.
    const bool volume_chain = resource.img_dim == 2u && !resource.layer_stride_bytes &&
                              !resource.layer_mip_offset_bytes &&
                              resource.mip_chain_base_level == 0u;
    if (!sampled_mip_chain_format_supported(resource.format, components, volume_chain)) return {};
    // One or two sRGB bytes per texel have no image format here; they are converted to four.
    if (resource.format == DataFormat::Unorm8 && resource.srgb && components < 4u && !volume_chain)
        return {};
    const uint32_t packed_bytes = packed_image_texel_bytes(resource.format);
    const uint32_t texel_bytes =
        packed_bytes ? packed_bytes : data_format_bytes(resource.format) * components;
    if (!texel_bytes || texel_bytes != resource.mip_chain_bytes_per_block) return {};
    return array_of_chains(resource) ? array_chain_plan(resource)
                                     : shader_resource_mip_chain_plan(resource);
}

}   // namespace

ShaderResource shader_resource_layer(const ShaderResource& resource, uint32_t layer) {
    ShaderResource out = resource;
    out.img_dim = 1u;
    out.depth = 1u;
    const uint64_t offset = uint64_t{resource.layer_stride_bytes} * layer +
                            (resource.in_mip_tail ? 0u : resource.layer_mip_offset_bytes);
    out.gpu_addr += offset;
    if (out.host_data) {
        const uint64_t held = std::min<uint64_t>(offset, out.host_data_size);
        out.host_data += held;
        out.host_data_size -= held;
        out.host_data_prefix_bytes += held;
    }
    out.layer_stride_bytes = 0;
    out.layer_mip_offset_bytes = 0;
    return out;
}

MipChainPlan shader_resource_compute_mip_chain_plan(const ShaderResource& resource) {
    return compute_chain_plan(resource);
}

namespace {
MipChainPlan mip_chain_plan_impl(const ShaderResource& resource, uint32_t block_bytes);
} // namespace

MipChainPlan shader_resource_mip_chain_plan(const ShaderResource& resource) {
    return mip_chain_plan_impl(resource, 0u);
}

MipChainPlan shader_resource_block_mip_chain_plan(const ShaderResource& resource,
                                                  uint32_t block_bytes) {
    if (!block_bytes) return {};
    return mip_chain_plan_impl(resource, block_bytes);
}

namespace {
// `block_bytes` 0: uncompressed, one element per texel. Nonzero: a 4x4 block-compressed format with
// that many bytes per block, whose element grid is ceil(w/4) x ceil(h/4). Only power-of-two extents
// are admitted for a block format: there, each level's element extent derived from its own texel
// extent (ceil((w>>L)/4)) equals the level-zero element extent shifted (rounded up), so the
// placement tiled_mip_level_layout computes and the blocks the caller detiles cannot disagree.
MipChainPlan mip_chain_plan_impl(const ShaderResource& resource, uint32_t block_bytes) {
    MipChainPlan plan;
    if (resource.cls != ResourceClass::Texture) return plan;
    if (resource.declared_mip_levels < 2u || resource.sample_count != 1u) return plan;
    // A selected level that is itself packed in the shared tail leaves `gpu_addr` at the allocation
    // base while every sibling level shares that same block. That is a DIFFERENT placement from the
    // ordinary "selected level owns a disjoint byte range" form, not an unmodelled one: the element
    // coordinates that address it inside the block come from the same AddrLib derivation
    // (`TiledMipLevelLayout::tail_x/tail_y`), and `agc_shader_layout` already publishes the selected
    // level's own pair as `mip_tail_x/mip_tail_y`. It is admitted here (#3134 -- Stray's 32x32
    // R16G16_UINT six-level pyramid is entirely inside one tail block, so refusing the tail refused
    // the whole resource class), and the agreement between the two derivations is PROVEN below
    // rather than assumed: if they named different bytes, `gpu_addr` and `levels[0]` would disagree
    // about where the selected level is.
    // A layered view selects one slice of a per-slice chain, and a compressed base is not
    // ordinary tiled texels at any level. Both remain fail-closed. Volumes take their own
    // branch below: a 3D view's chain lives in one shared tail block, so `depth != 1` is the
    // volume shape there, not a slice count.
    if (resource.img_dim != 1u && resource.img_dim != 5u && resource.img_dim != 2u) return plan;
    const bool volume = resource.img_dim == 2u;
    if (!volume && resource.depth != 1u) return plan;
    if (resource.layer_stride_bytes || resource.layer_mip_offset_bytes) return plan;
    if (resource.compression_enabled || resource.metadata_addr) return plan;

    const uint32_t element_width = resource.mip_chain_element_width;
    const uint32_t element_height = resource.mip_chain_element_height;
    const uint32_t bytes_per_block = resource.mip_chain_bytes_per_block;
    const uint32_t max_mip = resource.mip_chain_max_level;
    if (!element_width || !element_height || !bytes_per_block || max_mip >= 16u) return plan;
    // Only the view that starts at the allocation's own level zero is modelled. A shifted BASE_LEVEL
    // would need every offset rebased onto the selected level, and no measured title issues one
    // alongside a dynamic mip operand.
    if (resource.mip_chain_base_level != 0u) return plan;
    // For an uncompressed format this equality is what proves the element grid and the texel extent
    // agree. A block format proves the same through its 4x4 grid (see the power-of-two note above).
    if (block_bytes) {
        if (bytes_per_block != block_bytes || element_width != (resource.width + 3u) / 4u ||
            element_height != (resource.height + 3u) / 4u || !std::has_single_bit(resource.width) ||
            !std::has_single_bit(resource.height))
            return plan;
    } else if (element_width != resource.width || element_height != resource.height) {
        return plan;
    }
    if (resource.declared_mip_levels > max_mip + 1u) return plan;
    // Linear chains place each level on a 256-byte-aligned pitch, which the per-level copy below
    // does not yet reproduce; every measured multi-level guest texture here is tiled.
    if (!tile_mode_is_tiled(resource.tile_mode)) return plan;

    const uint32_t full =
        volume ? full_volume_mip_chain_levels(resource.width, resource.height, resource.depth)
               : full_mip_chain_levels(resource.width, resource.height);
    if (!full) return plan;
    const uint32_t level_count = std::min(resource.declared_mip_levels, full);
    if (level_count < 2u) return plan;

    // A volume's byte span is one shared 64 KiB block when level zero is in the tail, or else every
    // slab of the chain. Never a 2D chain byte count.
    size_t allocation_bytes = 0;
    if (!volume) {
        allocation_bytes = tiled_mip_chain_bytes(element_width, element_height, bytes_per_block,
                                                 resource.tile_mode, max_mip);
        if (!allocation_bytes) return plan;
    }

    plan.levels.resize(level_count);
    for (uint32_t level = 0; level < level_count; ++level) {
        MipChainLevel& out = plan.levels[level];
        out.width = std::max(resource.width >> level, 1u);
        out.height = std::max(resource.height >> level, 1u);
        if (volume) {
            // resource.depth is the allocation's level-zero depth: the base-level-only rule
            // above means the selected level IS level zero, so no separate element-depth
            // provenance is needed the way the shifted width/height are.
            out.depth = std::max(resource.depth >> level, 1u);
            if (!resource.in_mip_tail) {
                out.volume =
                    tiled_volume_mip_layout(element_width, element_height, resource.depth,
                                            bytes_per_block, resource.tile_mode, max_mip, level);
                if (!out.volume.supported) return {};
                allocation_bytes = out.volume.allocation_bytes;
                out.in_tail = out.volume.in_tail;
                out.byte_size = allocation_bytes;
                out.tail_x = out.volume.tail_x;
                out.tail_y = out.volume.tail_y;
                continue;
            }
            const TiledVolumeTailLayout tlayout =
                tiled_volume_tail_layout(element_width, element_height, resource.depth,
                                         bytes_per_block, resource.tile_mode, max_mip, level);
            if (!tlayout.supported || !tlayout.tail_block_bytes) return {};
            if (!allocation_bytes) {
                allocation_bytes = tlayout.tail_block_bytes;
            } else if (allocation_bytes != tlayout.tail_block_bytes) {
                return {};
            }
            out.in_tail = true;
            out.byte_offset = 0;
            out.byte_size = tlayout.tail_block_bytes;
            out.tail_x = tlayout.tail_x;
            out.tail_y = tlayout.tail_y;
            out.tail_block_bytes = tlayout.tail_block_bytes;
        } else {
            const TiledMipLevelLayout layout = tiled_mip_level_layout(
                element_width, element_height, bytes_per_block, resource.tile_mode, max_mip, level);
            if (!layout.supported) return {};
            out.in_tail = layout.in_tail;
            if (layout.in_tail) {
                // Tail levels are addressed by element coordinate inside the allocation's
                // first block.
                if (!layout.tail_block_bytes) return {};
                out.byte_offset = 0;
                out.byte_size = layout.tail_block_bytes;
                out.tail_x = layout.tail_x;
                out.tail_y = layout.tail_y;
                out.tail_byte_offset = layout.byte_offset;
                out.tail_block_bytes = layout.tail_block_bytes;
            } else {
                out.byte_offset = layout.byte_offset;
                out.byte_size =
                    block_bytes
                        ? tiled_elements_bytes((out.width + 3u) / 4u, (out.height + 3u) / 4u,
                                               bytes_per_block, resource.tile_mode)
                        : tiled_surface_bytes(out.width, out.height, resource.tile_mode, 0,
                                              bytes_per_block);
                if (!out.byte_size) return {};
            }
        }
        if (out.byte_offset > allocation_bytes ||
            out.byte_size > allocation_bytes - out.byte_offset)
            return {};
    }
    // The selected level must be the one the resource's own fields describe, or `gpu_addr` and
    // `levels[0]` name different bytes. For a tail-packed selected level that means the two
    // independent derivations -- this plan's, and the descriptor decode's -- must agree on the
    // in-block placement as well as on the fact of being in the tail. An interleaved volume always
    // names the whole allocation, and only its layout says which levels are in each slab's tail.
    const bool interleaved = volume && !resource.in_mip_tail;
    if (!interleaved && plan.levels[0].in_tail != resource.in_mip_tail) return {};
    if (!interleaved && plan.levels[0].in_tail &&
        (plan.levels[0].byte_offset != 0u || plan.levels[0].tail_x != resource.mip_tail_x ||
         plan.levels[0].tail_y != resource.mip_tail_y ||
         plan.levels[0].tail_block_bytes != resource.mip_tail_bytes))
        return {};
    plan.valid = true;
    plan.level_count = level_count;
    plan.allocation_bytes = allocation_bytes;
    return plan;
}
} // namespace

bool shader_resource_host_data_covers_mip_chain(const ShaderResource& resource,
                                                const MipChainPlan& plan) {
    if (!compiler_resource_has_host_data(resource) || !plan.valid || plan.levels.empty()) return false;
    const uint64_t prefix = mip_chain_prefix_bytes(plan);
    // The selected level is the allocation's LAST stored level, so this cannot underflow for any
    // plan this function accepts -- but the plan is an input, so prove it rather than assume it.
    if (plan.allocation_bytes < prefix) return false;
    return resource.host_data_prefix_bytes >= prefix &&
           resource.host_data_size >= plan.allocation_bytes - prefix;
}

bool shader_resource_compute_mip_chain_allocation(const ShaderResource& resource,
                                                  uint64_t& prefix_bytes, uint64_t& total_bytes) {
    prefix_bytes = 0;
    total_bytes = 0;
    const MipChainPlan plan = compute_chain_plan(resource);
    if (!plan.valid || plan.levels.empty()) return false;
    prefix_bytes = mip_chain_prefix_bytes(plan);
    total_bytes = plan.allocation_bytes;
    return true;
}

uint32_t shader_resource_compute_mip_chain_levels(const ShaderResource& resource) {
    const MipChainPlan plan = compute_chain_plan(resource);
    if (!plan.valid) return 1u;
    // The allocation base sits BELOW gpu_addr, so a host-backed resource must own that prefix as
    // well as the selected level. A capture that owned the whole allocation does (#3202); a
    // synthetic fixture, a compute-internal snapshot and a `gpu_replay --override-resource`
    // replacement do not, and they must keep declining -- the levels they do not own are not the
    // guest's bytes, and synthesizing them is the failure mode this whole path exists to avoid.
    if (compiler_resource_has_host_data(resource) && !shader_resource_host_data_covers_mip_chain(resource, plan))
        return 1u;
    return plan.level_count;
}

} // namespace prosper::gpu
