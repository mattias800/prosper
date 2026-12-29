// mip_chain_plan.hpp — where every level of a guest texture's declared mip chain lives, and whether
// the compute backend materializes that chain.
//
// The T# declares a chain length (`declared_mip_levels`); `image_base_level_view` resolves the
// SELECTED level and shifts `gpu_addr`/`width`/`height` onto it. Nothing downstream could place the
// OTHER levels, so the compute backend created every image with `mipLevels = 1` and the recompiler
// declined IMAGE_LOAD_MIP whenever the descriptor declared more than one level — an operation the
// guest genuinely issues (#3048, Sonic Frontiers' three scene-width stage kernels).
//
// This header answers both halves from ONE derivation so they cannot disagree: the backend asks how
// many levels to create and where each level's guest bytes are, and the recompiler asks whether an
// explicit LOD may be emitted at all. Reject-by-default — an unmodelled shape yields `level_count 1`
// and the historical single-level behaviour, never a guessed offset.
#pragma once
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"

#include <cstdint>
#include <vector>

namespace prosper::gpu {

// One level's source placement inside the guest allocation. `byte_offset` is measured from the
// ALLOCATION base (which is below `ShaderResource::gpu_addr` whenever the selected level is not the
// allocation's first stored byte). A packed-tail level shares the allocation's first macroblock, so
// it reports `byte_offset 0` plus the element coordinates the tail-aware detile helpers consume.
struct MipChainLevel {
    uint32_t width = 0;
    uint32_t height = 0;
    // Per-LEVEL depth. Thin-2D levels leave this zero (their upload and copy regions are
    // depth-1 by construction); volume-tail levels carry their shifted depth, which the
    // volume uploader and the per-level copy extents read.
    uint32_t depth = 0;
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;
    uint32_t tail_x = 0;
    uint32_t tail_y = 0;
    uint32_t tail_block_bytes = 0;
    uint64_t tail_byte_offset =
        0;   // the same place in bytes, from the block's start (thin 2D only)
    bool in_tail = false;
    // Set for a 3D chain whose level zero is not itself in the tail. Its levels are interleaved per
    // slab, so byte_offset is 0, byte_size is the whole allocation and this places the texels.
    TiledVolumeMipLayout volume;
};

struct MipChainPlan {
    bool valid = false;
    uint32_t level_count = 1;
    // levels[0] is the resource's own selected level, so `allocation_base` is
    // `gpu_addr - levels[0].byte_offset` and `allocation_bytes` bounds the readable span.
    uint64_t allocation_bytes = 0;
    std::vector<MipChainLevel> levels;
    // A 2D array holds a whole chain per layer, `layer_stride_bytes` apart. The placements above are
    // those of shader_resource_layer(resource, 0); the array's own `gpu_addr` is where that
    // layer's allocation begins, and `allocation_bytes` covers every layer.
    uint32_t layers = 1;
    uint64_t layer_bytes = 0;   // of one layer's chain; 0 when `layers` is 1
};

// One layer of an array as the plain 2D texture that it is.
ShaderResource shader_resource_layer(const ShaderResource& resource, uint32_t layer);

// How far the resource's address lies above the start of the chain's allocation.
inline uint64_t mip_chain_prefix_bytes(const MipChainPlan& plan) {
    return plan.layers > 1u || plan.levels.empty() ? 0u : plan.levels[0].byte_offset;
}

// Geometry only: where each declared level lives. Valid only when EVERY level of the chain resolves
// through the modelled GFX10 thin-2D placement.
MipChainPlan shader_resource_mip_chain_plan(const ShaderResource& resource);

// The same placement for a 4x4 BLOCK-COMPRESSED texture (`block_bytes` per block, 8 or 16): each
// level is ceil(w/4) x ceil(h/4) blocks at its tiled offset, and `MipChainLevel::byte_size` is the
// padded tiled element span. Power-of-two extents only (see the implementation). The graphics
// renderer uses it to upload a BCn texture's own guest mip chain natively (#3873), where the
// RGBA8 decoder path instead generates levels from level 0.
MipChainPlan shader_resource_block_mip_chain_plan(const ShaderResource& resource,
                                                  uint32_t block_bytes);

// Format eligibility shared by 3D chain view admission and compute materialization. Native
// sampled texels are copied at every level; Unorm8 x1 additionally broadcasts for a proven
// volume chain. Callers must still establish geometry, provenance and binding shape. Zero
// components uses the resource's single-component default.
bool sampled_mip_chain_format_supported(DataFormat format, uint32_t components, bool volume_chain);

// The number of mip levels the COMPUTE backend materializes for this resource. 1 means the
// historical single-level image. Called by `live_compute`'s image creation and by the recompiler's
// MIMG lowering; a divergence between the two would emit an explicit LOD against a level that does
// not exist, so both must read this one function (the #2265 lesson).
uint32_t shader_resource_compute_mip_chain_levels(const ShaderResource& resource);

// The chain those levels come from, valid when the function above can answer more than one. Unlike
// shader_resource_mip_chain_plan it also places the chains of a 2D array's layers.
MipChainPlan shader_resource_compute_mip_chain_plan(const ShaderResource& resource);

// The guest ALLOCATION a materializable chain is read from, independent of where its bytes come
// from: `total_bytes` is the whole allocation and `prefix_bytes` is how much of it lies BELOW
// `gpu_addr` (a tiled chain stores level zero last, so that is almost all of it). False leaves both
// outputs zero and means the resource keeps the historical single-level image.
//
// The capture writer calls this to decide how much to own; `shader_resource_compute_mip_chain_levels`
// answers from the same derivation whether a host-backed span owns enough. A capsule that captured
// less than this reports one level on replay rather than fetching levels it does not have (#3202).
bool shader_resource_compute_mip_chain_allocation(const ShaderResource& resource,
                                                  uint64_t& prefix_bytes, uint64_t& total_bytes);

// Does this resource's HOST backing own the whole allocation `plan` describes -- the prefix below
// `gpu_addr` as well as the selected level and everything above it? Guest-memory-backed resources
// never ask: they are bounded by `guest_readable` against the same span instead.
//
// One derivation, two consumers, for the same reason as the level count itself: the backend
// dereferences `host_data - levels[0].byte_offset` before it uploads, and the level count decides
// whether the compiled module may address those levels at all. If those two disagreed the module
// would fetch a level from bytes nobody proved were owned.
bool shader_resource_host_data_covers_mip_chain(const ShaderResource& resource,
                                                const MipChainPlan& plan);

// Where a level starts in guest memory. Levels of a packed tail share the allocation's address.
inline uint64_t mip_chain_level_address(const ShaderResource& resource, const MipChainPlan& plan,
                                        uint32_t level) {
    return resource.gpu_addr - plan.levels[0].byte_offset + plan.levels[level].byte_offset;
}

// Whether a view reads more than one renderer image can serve, or a level that its address does not name.
inline bool reads_several_layers_or_tail(const ShaderResource& r) {
    return r.in_mip_tail || (r.layer_stride_bytes && r.depth > 1u);
}

// The address of a colour target that selects this level: every tail level has its own.
inline uint64_t mip_chain_level_target_address(const ShaderResource& resource,
                                               const MipChainPlan& plan, uint32_t level) {
    return mip_chain_level_address(resource, plan, level) + plan.levels[level].tail_byte_offset;
}

// The complete chain implied by a level-zero extent (floor(log2(max(w,h))) + 1).
uint32_t full_mip_chain_levels(uint32_t width, uint32_t height);

// The complete chain implied by a level-zero volume extent (floor(log2(max(w,h,d))) + 1).
// Separate from the 2D form so widening one cannot silently change the other.
uint32_t full_volume_mip_chain_levels(uint32_t width, uint32_t height, uint32_t depth);

} // namespace prosper::gpu
