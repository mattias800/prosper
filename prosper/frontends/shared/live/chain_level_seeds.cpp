#include "shared/live/chain_level_seeds.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "shared/live/folded_target_bits.hpp"
#include "shared/live/live_target_format.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <unordered_set>

namespace prosper::frontend {
using prosper::gpu::LiveTargetImageImport;
using prosper::gpu::MipChainLevel;
using prosper::gpu::MipChainPlan;
using prosper::gpu::ShaderResource;

namespace {
// Whether copying the image's bits gives the texels that the chain's own format names.
bool holds_level_texels(const LiveTargetImageImport& held, const ShaderResource& resource,
                        const MipChainLevel& level, void* device) {
    return held.kind == LiveTargetImageImport::Kind::Color && held.device == device &&
           held.transfer_src && !held.component_order_bgra && held.width == level.width &&
           held.height == level.height &&
           live_target_pixel_format_bytes(held.format) == resource.mip_chain_bytes_per_block &&
           live_target_holds_guest_bits(static_cast<VkFormat>(held.guest_format),
                                        live_target_pixel_format_vk(held.format));
}
}   // namespace

MipChainPlan assembled_chain_plan(const ShaderResource& resource) {
    const bool flat = resource.depth == 1u && (resource.img_dim == 1u || resource.img_dim == 5u);
    if (!flat || resource.depth_compare ||
        prosper::gpu::shader_resource_compute_mip_chain_levels(resource) < 2u)
        return {};
    return prosper::gpu::shader_resource_mip_chain_plan(resource);
}

void release_renderer_levels(const std::vector<BoundImage::LayerSeed>& seeds) {
    for (const auto& seed : seeds)
        if (seed.target_addr)
            prosper::gpu::release_live_render_target_image(seed.target_addr, seed.image);
}

bool pin_renderer_levels(const ShaderResource& resource, const MipChainPlan& plan, void* device,
                         uint32_t render_scale, std::vector<BoundImage::LayerSeed>& seeds) {
    seeds.assign(plan.level_count, {});
    bool any = false, other_form = false;
    for (uint32_t level = 0; level < plan.level_count; ++level) {
        const uint64_t address =
            prosper::gpu::mip_chain_level_target_address(resource, plan, level);
        if (!prosper::gpu::is_live_render_target(address)) continue;
        LiveTargetImageImport held;
        const bool pinned =
            prosper::gpu::import_live_render_target_image(address,
                                                          {.width = plan.levels[level].width,
                                                           .height = plan.levels[level].height,
                                                           .render_scale = render_scale},
                                                          held);
        if (pinned && holds_level_texels(held, resource, plan.levels[level], device)) {
            seeds[level].image = static_cast<VkImage>(held.image);
            seeds[level].target_addr = address;
            seeds[level].target_layout = held.layout;
            any = true;
            continue;
        }
        if (pinned) prosper::gpu::release_live_render_target_image(address, held.image);
        // An image of another extent is another surface, or another level of the packed tail.
        const bool same_extent =
            held.width == plan.levels[level].width && held.height == plan.levels[level].height;
        if (pinned && !same_extent && level) continue;
        other_form = true;
        break;
    }
    if (any && !other_form) return true;
    release_renderer_levels(seeds);
    seeds.clear();
    return false;
}

void report_chain_sources(const ShaderResource& resource, uint64_t program,
                          const std::string& levels) {
    static std::mutex mutex;
    static std::unordered_set<uint64_t> reported;
    const std::lock_guard<std::mutex> lock(mutex);
    if (reported.size() >= 64 || !reported.insert(resource.gpu_addr).second) return;
    std::fprintf(stderr,
                 "[compute-mip-chain] program=0x%llx addr=0x%llx %ux%u is assembled on the GPU, "
                 "level by level:%s\n",
                 static_cast<unsigned long long>(program),
                 static_cast<unsigned long long>(resource.gpu_addr), resource.width,
                 resource.height, levels.c_str());
}
}   // namespace prosper::frontend
