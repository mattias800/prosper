#pragma once
// A sampled 2D mip chain whose levels have separate sources: the renderer drew some, a dispatch
// stored others, guest memory has the rest. The image is assembled on the GPU, level by level.
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute_bound_resources.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace prosper::frontend {
// The chain of a sampled one-layer 2D view, or an invalid plan when it has no levels to assemble.
prosper::gpu::MipChainPlan assembled_chain_plan(const prosper::gpu::ShaderResource& resource);

// Pins every level that the renderer holds as this chain's own texels: `seeds` gets one entry per
// level. False, with nothing pinned, when it holds none, or holds a level in a form that cannot be
// copied as bits: guest memory does not have those texels.
bool pin_renderer_levels(const prosper::gpu::ShaderResource& resource,
                         const prosper::gpu::MipChainPlan& plan, void* device,
                         uint32_t render_scale, std::vector<BoundImage::LayerSeed>& seeds);

// Drops the pins that pin_renderer_levels took.
void release_renderer_levels(const std::vector<BoundImage::LayerSeed>& seeds);

// Once per chain: where each level came from.
void report_chain_sources(const prosper::gpu::ShaderResource& resource, uint64_t program,
                          const std::string& levels);
}   // namespace prosper::frontend
