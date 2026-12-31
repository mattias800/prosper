// Level zero of a sampled 3D texture, and the smaller levels packed behind it.
#pragma once
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::frontend::submit_renderer {

// Reads level zero of a 3D texture into `pixels`, tightly packed. When the guest bytes are too short
// for the layout, all `pixel_bytes` become zero and one line is logged.
void decode_volume_level_zero(uint8_t* pixels, size_t pixel_bytes, const uint8_t* guest,
                              size_t guest_bytes, const prosper::gpu::ShaderResource& resource,
                              uint32_t bytes_per_texel);

// The guest bytes that the decode of a block-compressed 3D texture reads.
size_t block_volume_source_bytes(const prosper::gpu::ShaderResource& resource, bool tiled);

// The same for a block-compressed 3D texture that is decoded to RGBA8.
void decode_block_compressed_volume(
    std::vector<uint8_t>& pixels, const prosper::gpu::ShaderResource& resource,
    const std::function<size_t(uint8_t*, uint64_t, size_t)>& read_guest);

// Appends levels 1..N-1 of `plan` to `pixels`, which holds the tightly packed level zero: RGBA8, or
// the guest's own texels of an integer format. The
// result is the layout backend_texture_chain_bytes describes. `read_guest(dst, address, bytes)`
// returns how many bytes it could read. On false `pixels` is left as it was and one line is logged:
// the texture then has level zero only.
bool append_volume_chain_levels(
    std::vector<uint8_t>& pixels, const prosper::gpu::MipChainPlan& plan,
    const prosper::gpu::ShaderResource& resource,
    const std::function<size_t(uint8_t*, uint64_t, size_t)>& read_guest);

// The chain of a 3D texture whose smaller levels are uploaded, or an invalid plan: RGBA8 and the
// integers of `integer_format`, whose texels go to the backend unchanged, and block formats, which
// are decoded to RGBA8. Any other placed chain is sampled at level zero at every distance, and named
// once per format and extent.
prosper::gpu::MipChainPlan uploaded_volume_chain(const prosper::gpu::ShaderResource& resource,
                                                 VkFormat integer_format = VK_FORMAT_UNDEFINED);

}   // namespace prosper::frontend::submit_renderer
