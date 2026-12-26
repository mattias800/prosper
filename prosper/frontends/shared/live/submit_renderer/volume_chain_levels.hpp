// Level zero of a sampled 3D texture, and the smaller levels packed behind it.
#pragma once
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace prosper::frontend::submit_renderer {

// Reads level zero of a 3D texture into `pixels`, tightly packed. When the guest bytes are too short
// for the layout, all `pixel_bytes` become zero and one line is logged.
void decode_volume_level_zero(uint8_t* pixels, size_t pixel_bytes, const uint8_t* guest,
                              size_t guest_bytes, const prosper::gpu::ShaderResource& resource,
                              uint32_t bytes_per_texel);

// The same for a block-compressed 3D texture that is decoded to RGBA8.
void decode_block_compressed_volume(
    std::vector<uint8_t>& pixels, const prosper::gpu::ShaderResource& resource,
    const std::function<size_t(uint8_t*, uint64_t, size_t)>& read_guest);

// Appends levels 1..N-1 of `plan` to `pixels`, which holds the tightly packed RGBA8 level zero. The
// result is the layout backend_texture_chain_bytes describes. `read_guest(dst, address, bytes)`
// returns how many bytes it could read. On false `pixels` is left as it was and one line is logged:
// the texture then has level zero only.
bool append_volume_chain_levels(
    std::vector<uint8_t>& pixels, const prosper::gpu::MipChainPlan& plan,
    const prosper::gpu::ShaderResource& resource,
    const std::function<size_t(uint8_t*, uint64_t, size_t)>& read_guest);

// One line per format and extent for a 3D texture whose levels are placed but not uploaded, because
// the graphics path converts its texels. It is sampled at level zero at every distance.
void report_volume_chain_level_zero_only(const prosper::gpu::ShaderResource& resource);

}   // namespace prosper::frontend::submit_renderer
