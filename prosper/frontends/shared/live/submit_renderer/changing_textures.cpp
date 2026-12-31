#include "shared/live/submit_renderer/changing_textures.hpp"
#include "fixtures/render_runner.h"
#include "diagnostics/env_submit.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/gpu_detile_seed.hpp"
#include "shared/live/submit_renderer/native_texel_format.hpp"
#include <algorithm>

namespace prosper::frontend::submit_renderer {
namespace {
constexpr uint8_t kChanging = 4, kHighestScore = 8, kUsesBetweenRenewals = 16;
constexpr size_t kMostTextures = 4096;
}   // namespace

bool ChangingTextures::changed(size_t identity) {
    if (seen_.size() >= kMostTextures && !seen_.contains(identity)) seen_.clear();
    Seen& seen = seen_[identity];
    seen.score = std::min<uint8_t>(seen.score + 2, kHighestScore);
    if (seen.score < kChanging || ++seen.on_gpu >= kUsesBetweenRenewals) {
        seen.on_gpu = 0;
        return false;
    }
    return true;
}

void ChangingTextures::unchanged(size_t identity) {
    const auto seen = seen_.find(identity);
    if (seen != seen_.end() && --seen->second.score == 0) seen_.erase(seen);
}

ChangingTextures& changing_textures() {
    static thread_local ChangingTextures textures;   // of the thread that builds draw resources
    return textures;
}

namespace {
bool enabled_without_diagnostics() {
    // NOLINTBEGIN(concurrency-mt-unsafe): one process-lifetime read; nothing sets these mid-run.
    static const bool enabled =
        !PROSPER_ENV_ON("PROSPER_NO_CHANGING_TEXTURE_DETILE") &&
        !PROSPER_ENV_VALUE("PROSPER_PITCH") && !PROSPER_ENV_VALUE("PROSPER_DETILE") &&
        !PROSPER_ENV_VALUE("PROSPER_TESTTEX") && !PROSPER_ENV_VALUE("PROSPER_TESTLUT32") &&
        !PROSPER_ENV_VALUE("PROSPER_DUMP_TEX") && !PROSPER_ENV_VALUE("PROSPER_DUMP_RAWTEX") &&
        !PROSPER_ENV_VALUE("PROSPER_DUMP_RAWTILE") && !PROSPER_ENV_VALUE("PROSPER_NODETILE") &&
        !PROSPER_ENV_VALUE("PROSPER_SLICEMAP") && !PROSPER_ENV_ON("PROSPER_NO_GPU_DETILE");
    // NOLINTEND(concurrency-mt-unsafe)
    return enabled;
}

bool upload_only_untiles(const prosper::gpu::ShaderResource& r, VkFormat format, bool guest_texels,
                         const prosper::gpu::MipChainPlan* chain) {
    using prosper::gpu::DataFormat;
    guest_texels |= (!r.depth_compare && r.format == DataFormat::Unorm8 && r.num_components == 4u &&
                     (format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_R8G8B8A8_SRGB));
    return guest_texels && format != VK_FORMAT_UNDEFINED &&
           guest_texel_bytes(r) == prosper::test::backend_color_bytes_per_pixel(format) &&
           r.cls == prosper::gpu::ResourceClass::Texture && r.img_dim == 1u && r.depth == 1u &&
           r.sample_count == 1u && (r.declared_mip_levels == 1u || chain) && !r.in_mip_tail &&
           !r.compression_enabled && !r.host_data && !r.layer_stride_bytes &&
           !r.layer_mip_offset_bytes && r.format != DataFormat::Uint10_11_11 &&
           prosper::gpu::tiled_surface_bytes(r.width, r.height, r.tile_mode, 0,
                                             guest_texel_bytes(r)) >=
               gpu_detile_fewest_bytes().load(std::memory_order_relaxed);
}

}   // namespace

bool left_to_the_gpu(const prosper::gpu::ShaderResource& resource, VkFormat format,
                     bool guest_texels, const prosper::gpu::MipChainPlan* chain, size_t identity) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): sampled per submit, so that a test can set it
    return !PROSPER_ENV_ON_PER_SUBMIT("PROSPER_GFXLOG") && enabled_without_diagnostics() &&
           upload_only_untiles(resource, format, guest_texels, chain) &&
           changing_textures().changed(identity);
}

std::shared_ptr<prosper::test::GpuDetileUpload>
upload_guest_pages(const prosper::gpu::ShaderResource& resource, uint64_t address, VkFormat format,
                   const prosper::gpu::MipChainPlan* chain) {
    if (chain) address -= chain->levels[0].byte_offset;
    return prosper::test::prepare_guest_page_detile(resource, address, guest_texel_bytes(resource),
                                                    format, chain);
}

}   // namespace prosper::frontend::submit_renderer
