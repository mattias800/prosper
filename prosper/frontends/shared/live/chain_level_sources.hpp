// Where the levels below zero of a compute shader's sampled mip chain come from. Level zero has its
// own upload path in live_compute.cpp.
#pragma once
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace prosper::frontend {

// The renderer holds one of the levels 1.., so guest memory is not the only source of the chain and
// an image built from it may not be cached against guest memory.
bool renderer_holds_chain_level(const prosper::gpu::ShaderResource& resource,
                                const prosper::gpu::MipChainPlan& plan);

// The first byte of the chain's allocation, or null when the whole allocation is not readable.
const uint8_t* chain_allocation(const prosper::gpu::ShaderResource& resource,
                                const prosper::gpu::MipChainPlan& plan);

// What the compiled module can read of a chain besides the base level, least demanding first.
enum class ChainNeed : uint8_t {
    BaseLevel,
    Sampled,   // a sample whose level may be another one
    Fetched,   // a fetch whose level may be another one; undefined when the image lacks it
};

// One need per descriptor. Bindings of one T# and S# share an image, so each of them gets what the
// most demanding one needs: the first binding would otherwise decide the level count for all.
std::vector<ChainNeed> chain_needs(std::span<const prosper::gpu::SpirvDescriptorBinding> images,
                                   const prosper::gpu::ShaderResourceTable* resources);

// Writes levels 1.. of a 2D chain, or of every layer of an array of them (a level's layers one after
// the other), into `upload` at `staging_offsets`. A level the renderer holds at
// the same extent comes from its pixels, every other level from guest memory. The levels keep the
// guest's texels, so the image must have the guest's own format. Returns why a level cannot be
// filled, or null.
// The bytes of one layer's level as an image is filled from it: texels, or 4x4 blocks.
uint64_t chain_level_bytes(const prosper::gpu::ShaderResource& resource,
                           const prosper::gpu::MipChainLevel& level);

const char* fill_chain_levels(const prosper::gpu::ShaderResource& resource,
                              const prosper::gpu::MipChainPlan& plan,
                              std::span<const uint64_t> staging_offsets, ChainNeed need,
                              uint8_t* upload);

// Writes the levels from guest memory whose entry in `wanted` is set, level zero at offset zero.
const char* fill_guest_levels(const prosper::gpu::ShaderResource& resource,
                              const prosper::gpu::MipChainPlan& plan,
                              std::span<const uint64_t> staging_offsets,
                              const std::vector<bool>& wanted, uint8_t* upload);

// The image has one level of the several its T# declares, and the program may sample another.
void announce_base_level_only(const prosper::gpu::ShaderResource& resource, uint64_t program,
                              bool renderer_image);

}   // namespace prosper::frontend
