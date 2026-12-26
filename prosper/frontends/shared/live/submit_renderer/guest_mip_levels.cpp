#include "shared/live/submit_renderer/guest_mip_levels.hpp"

#include "diagnostics/env_cache.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/submit_renderer/image_resources.hpp"

#include <algorithm>

namespace prosper::frontend::submit_renderer {
using prosper::gpu::MipChainLevel;
using prosper::gpu::MipChainPlan;
using prosper::gpu::ShaderResource;

MipChainPlan integer_mip_chain_plan(const ShaderResource& r, VkFormat format) {
    if (format == VK_FORMAT_UNDEFINED || r.format == prosper::gpu::DataFormat::Uint10_11_11 ||
        r.img_dim != 1u || r.declared_mip_levels < 2u || r.host_data ||
        !prosper::gpu::tile_mode_is_tiled(r.tile_mode))
        return {};
    MipChainPlan plan = prosper::gpu::shader_resource_mip_chain_plan(r);
    return plan.valid && plan.level_count > 1u ? plan : MipChainPlan{};
}

void read_guest_mip_levels(const ShaderResource& r, const MipChainPlan& plan,
                           uint64_t allocation_base, uint32_t block, uint32_t element_bytes,
                           std::vector<uint8_t>& texels) {
    std::fill(texels.begin(), texels.end(), uint8_t{0});
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one cached read of a process-start setting
    if (PROSPER_ENV_VALUE("PROSPER_NODETILE")) return;
    size_t offset = 0;
    for (const MipChainLevel& level : plan.levels) {
        const uint32_t w = (level.width + block - 1u) / block;
        const uint32_t h = (level.height + block - 1u) / block;
        const size_t bytes = size_t{w} * h * element_bytes;
        if (offset + bytes > texels.size()) {
            std::fill(texels.begin(), texels.end(), uint8_t{0});
            return;
        }
        // A level in the shared tail reads the allocation's first block at its own coordinates.
        const size_t span = level.in_tail ? level.tail_block_bytes : level.byte_size;
        DecodeScratchPool::Lease source = decode_scratch_pool().take(span);
        source.zero_tail(
            copy_shader_resource(r, source.data(), allocation_base + level.byte_offset, span));
        uint8_t* out = texels.data() + offset;
        if (level.in_tail)
            prosper::gpu::detile_elements_level(out, source.data(), span, w, h, element_bytes,
                                                r.tile_mode, level.tail_x, level.tail_y);
        else
            prosper::gpu::detile_elements(out, source.data(), span, w, h, element_bytes,
                                          r.tile_mode);
        offset += bytes;
    }
}

}   // namespace prosper::frontend::submit_renderer
