#pragma once
// A draw's 2D texture whose smaller levels are the guest's own: every level is detiled at its own
// place in the allocation and packed level zero first, as backend_texture_chain_bytes describes.
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace prosper::frontend::submit_renderer {

// The levels of a tiled integer texture that is uploaded in the guest's own texels (`format`, from
// integer_sampled_format), or an invalid plan when it has one level or none can be placed. An
// integer level cannot be generated: Vulkan does not filter integers.
prosper::gpu::MipChainPlan integer_mip_chain_plan(const prosper::gpu::ShaderResource& resource,
                                                  VkFormat format);

// Reads every level of `plan` into `texels`, whose size is that of the packed chain. `block` is 4 for
// a block-compressed format, else 1; `element_bytes` is one block or texel. All zero on a mismatch.
void read_guest_mip_levels(const prosper::gpu::ShaderResource& resource,
                           const prosper::gpu::MipChainPlan& plan, uint64_t allocation_base,
                           uint32_t block, uint32_t element_bytes, std::vector<uint8_t>& texels);

}   // namespace prosper::frontend::submit_renderer
