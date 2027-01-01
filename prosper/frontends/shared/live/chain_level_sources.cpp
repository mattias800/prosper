#include "shared/live/chain_level_sources.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/image_identity.hpp"
#include "gpu/resources/volume_chain_upload.hpp"
#include "gpu/texture/bc_decode.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/folded_target_bits.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_target_format.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace prosper::frontend {
namespace {
using prosper::gpu::DataFormat;
using prosper::gpu::LiveTargetPixelFormat;
using prosper::gpu::LiveTargetSnapshot;
using prosper::gpu::MipChainLevel;
using prosper::gpu::MipChainPlan;
using prosper::gpu::ShaderResource;

uint64_t level_address(const ShaderResource& resource, const MipChainPlan& plan, uint32_t level) {
    return prosper::gpu::mip_chain_level_target_address(resource, plan, level);
}

ShaderResource layer_of(const ShaderResource& resource, uint32_t layer) {
    return prosper::gpu::shader_resource_layer(resource, layer);
}

enum class RendererLevel : uint8_t {
    None,
    Copied,
    Unusable,
};

ChainNeed own_need(const prosper::gpu::SpirvDescriptorBinding& image,
                   const ShaderResource& resource) {
    if (image.kind == prosper::gpu::SpirvDescriptorKind::StorageImage) return ChainNeed::BaseLevel;
    if (image.mip_fetch) return ChainNeed::Fetched;
    // The sampler moves an explicit level zero as well.
    const bool raised =
        image.normalized_sampling && (resource.min_lod > 0.0f || resource.lod_bias > 0.0f);
    return image.mip_sample || raised ? ChainNeed::Sampled : ChainNeed::BaseLevel;
}

RendererLevel copy_renderer_level(const ShaderResource& resource, const MipChainPlan& plan,
                                  uint32_t level, uint8_t* destination) {
    const uint64_t address = level_address(resource, plan, level);
    if (prosper::gpu::bc_block_bytes(resource.format)) return RendererLevel::None;
    if (!prosper::gpu::is_live_render_target(address)) return RendererLevel::None;
    const uint32_t components = resource.num_components ? resource.num_components : 1u;
    LiveTargetSnapshot held;
    if (!prosper::gpu::read_live_render_target(address, held) || !held.pixels)
        return RendererLevel::Unusable;
    const MipChainLevel& wanted = plan.levels[level];
    if (held.width != wanted.width || held.height != wanted.height) return RendererLevel::None;
    const size_t bytes =
        size_t{wanted.width} * wanted.height * size_t{resource.mip_chain_bytes_per_block};
    if (resource.format == DataFormat::Float10_11_11)
        return pack_live_target_r11g11b10(held, destination, bytes) ? RendererLevel::Copied
                                                                    : RendererLevel::Unusable;
    restore_guest_component_order(held);
    // The level is copied as bits, so a normalized view is asked for as the integers it is made of.
    const DataFormat bits = resource.format == DataFormat::Unorm16 ? DataFormat::Uint16
                            : resource.format == DataFormat::Unorm2_10_10_10
                                ? DataFormat::Uint2_10_10_10
                                : resource.format;
    switch (restore_folded_target_bits(held, bits, components, false)) {
        case FoldedTarget::Lost: return RendererLevel::Unusable;
        case FoldedTarget::GuestMemory: return RendererLevel::None;
        case FoldedTarget::Unfolded:
        case FoldedTarget::Restored: break;
    }
    const bool same_texels =
        direct_sampled_rtt_compatible(resource.format, components, held.format, false) ||
        sampled_rtt_snapshot_byte_compatible(bits, components, held.format);
    if (!same_texels || held.pixels->size() != bytes) return RendererLevel::Unusable;
    std::memcpy(destination, held.pixels->data(), bytes);
    return RendererLevel::Copied;
}

void announce_stale_level(const ShaderResource& resource, uint32_t level, const char* why) {
    static std::mutex mutex;
    static std::set<uint64_t> reported;
    const std::lock_guard<std::mutex> lock(mutex);
    if (reported.insert(resource.gpu_addr).second)
        std::fprintf(stderr,
                     "[compute-mip-chain] level %u of addr=0x%llx is filled from guest memory: "
                     "%s\n",
                     level, static_cast<unsigned long long>(resource.gpu_addr), why);
}
}   // namespace

bool renderer_holds_chain_level(const ShaderResource& resource, const MipChainPlan& plan) {
    if (prosper::gpu::mip_chain_plan_is_volume(plan)) return false;
    for (uint32_t layer = 0; layer < plan.layers; ++layer) {
        const ShaderResource one = plan.layers > 1u ? layer_of(resource, layer) : resource;
        for (uint32_t level = 1; level < plan.level_count; ++level)
            if (prosper::gpu::is_live_render_target(level_address(one, plan, level))) return true;
    }
    return false;
}

std::vector<ChainNeed> chain_needs(std::span<const prosper::gpu::SpirvDescriptorBinding> images,
                                   const prosper::gpu::ShaderResourceTable* resources) {
    std::vector<ChainNeed> needs(images.size(), ChainNeed::BaseLevel);
    if (!resources) return needs;
    std::vector<const ShaderResource*> chains(images.size(), nullptr);
    for (size_t i = 0; i < images.size(); ++i) {
        const ShaderResource* resource = resources->by_binding(images[i].binding);
        if (!resource) continue;
        needs[i] = own_need(images[i], *resource);
        if (images[i].kind == prosper::gpu::SpirvDescriptorKind::StorageImage ||
            prosper::gpu::shader_resource_compute_mip_chain_levels(*resource) < 2u)
            continue;
        chains[i] = resource;
        for (size_t j = 0; j < i; ++j)
            if (chains[j] &&
                prosper::gpu::shader_resource_same_view(*chains[j], *resource, {}, {}, true) &&
                prosper::gpu::shader_resource_same_sampler(*chains[j], *resource)) {
                needs[i] = std::max(needs[i], needs[j]);
                needs[j] = needs[i];
            }
    }
    return needs;
}

uint64_t chain_level_bytes(const ShaderResource& resource, const MipChainLevel& level) {
    const uint32_t side = prosper::gpu::bc_block_bytes(resource.format) ? 4u : 1u;
    return uint64_t{(level.width + side - 1u) / side} * ((level.height + side - 1u) / side) *
           resource.mip_chain_bytes_per_block;
}

const uint8_t* chain_allocation(const ShaderResource& resource, const MipChainPlan& plan) {
    const uint64_t below = prosper::gpu::mip_chain_prefix_bytes(plan);
    if (resource.host_data)
        return prosper::gpu::shader_resource_host_data_covers_mip_chain(resource, plan)
                   ? resource.host_data - below
                   : nullptr;
    if (below > resource.gpu_addr || plan.allocation_bytes > UINT32_MAX ||
        !prosper::gpu::guest_readable(resource.gpu_addr - below,
                                      static_cast<uint32_t>(plan.allocation_bytes)))
        return nullptr;
    // NOLINTNEXTLINE(performance-no-int-to-ptr): guest addresses are host addresses.
    return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(resource.gpu_addr - below));
}

namespace {
void detile_level(const ShaderResource& resource, const MipChainLevel& source,
                  const uint8_t* allocation_base, uint8_t* destination) {
    const uint32_t texel_bytes = resource.mip_chain_bytes_per_block;
    const uint8_t* bytes = allocation_base + source.byte_offset;
    if (prosper::gpu::bc_block_bytes(resource.format)) {
        const uint32_t across = (source.width + 3u) / 4u, down = (source.height + 3u) / 4u;
        if (source.in_tail)
            prosper::gpu::detile_elements_level(destination, bytes, source.byte_size, across, down,
                                                texel_bytes, resource.tile_mode, source.tail_x,
                                                source.tail_y);
        else
            prosper::gpu::detile_elements(destination, bytes, source.byte_size, across, down,
                                          texel_bytes, resource.tile_mode);
        return;
    }
    if (source.in_tail)
        prosper::gpu::detile_surface_level(destination, bytes, source.byte_size, source.width,
                                           source.height, resource.tile_mode, texel_bytes,
                                           source.tail_x, source.tail_y);
    else
        prosper::gpu::detile_surface(destination, bytes, source.width, source.height,
                                     resource.tile_mode, 0, texel_bytes);
}
}   // namespace

const char* fill_guest_levels(const ShaderResource& resource, const MipChainPlan& plan,
                              std::span<const uint64_t> staging_offsets,
                              const std::vector<bool>& wanted, uint8_t* upload) {
    const uint8_t* allocation_base = chain_allocation(resource, plan);
    if (!allocation_base) return "declared mip chain allocation unreadable";
    if (staging_offsets.size() != plan.level_count || wanted.size() != plan.level_count || !upload)
        return "mip chain has no staging layout";
    for (uint32_t level = 0; level < plan.level_count; ++level)
        if (wanted[level])
            detile_level(resource, plan.levels[level], allocation_base,
                         upload + (level ? staging_offsets[level] : 0u));
    return nullptr;
}

namespace {
// Levels 1.. of one 2D chain; `layer` says which part of a level's staging bytes is its own.
const char* fill_one_chain(const ShaderResource& resource, const MipChainPlan& plan,
                           const uint8_t* allocation_base,
                           std::span<const uint64_t> staging_offsets, uint32_t layer,
                           ChainNeed need, uint8_t* upload) {
    for (uint32_t level = 1; level < plan.level_count; ++level) {
        const MipChainLevel& source = plan.levels[level];
        uint8_t* destination =
            upload + staging_offsets[level] + layer * chain_level_bytes(resource, source);
        const RendererLevel held = copy_renderer_level(resource, plan, level, destination);
        if (held == RendererLevel::Copied) continue;
        if (held == RendererLevel::Unusable) {
            if (need == ChainNeed::Fetched)
                return "a level of the mip chain is a render target of another format";
            announce_stale_level(resource, level, "it is a render target this view cannot read");
        }
        detile_level(resource, source, allocation_base, destination);
    }
    return nullptr;
}

}   // namespace

const char* fill_chain_levels(const ShaderResource& resource, const MipChainPlan& plan,
                              std::span<const uint64_t> staging_offsets, ChainNeed need,
                              uint8_t* upload) {
    const uint8_t* allocation_base = chain_allocation(resource, plan);
    if (!allocation_base) return "declared mip chain allocation unreadable";
    if (staging_offsets.size() != plan.level_count) return "mip chain has no staging layout";
    if (plan.layers == 1u)
        return fill_one_chain(resource, plan, allocation_base, staging_offsets, 0, need, upload);
    for (uint32_t layer = 0; layer < plan.layers; ++layer)
        if (const char* reason =
                fill_one_chain(layer_of(resource, layer), plan,
                               allocation_base + uint64_t{resource.layer_stride_bytes} * layer,
                               staging_offsets, layer, need, upload))
            return reason;
    return nullptr;
}

void announce_base_level_only(const ShaderResource& resource, uint64_t program,
                              bool renderer_image) {
    if (resource.declared_mip_levels < 2u) return;
    static std::mutex mutex;
    static std::set<std::pair<uint64_t, uint64_t>> reported;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!reported.emplace(program, resource.gpu_addr).second) return;
    std::fprintf(stderr,
                 "[compute-mip-chain] base level only: program=0x%llx may sample another of the "
                 "%u levels, but %s of addr=0x%llx has one (fmt=%u x%u tile=%u compressed=%d)\n",
                 static_cast<unsigned long long>(program), resource.declared_mip_levels,
                 renderer_image ? "the renderer's image" : "the image built",
                 static_cast<unsigned long long>(resource.gpu_addr),
                 static_cast<unsigned>(resource.format), resource.num_components,
                 resource.tile_mode, resource.compression_enabled ? 1 : 0);
}

}   // namespace prosper::frontend
