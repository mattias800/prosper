#include "shared/live/submit_renderer/texture_heap_binding.hpp"
#include "shared/live/submit_renderer/texture_heap_stale.hpp"
#include "fixtures/render_runner.h"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/texture_heap_vk.hpp"
#include "shared/live/submit_renderer/texture_heap_contents.hpp"

#include <algorithm>
#include <map>
#include <tuple>
#include <type_traits>

namespace prosper::frontend::submit_renderer {
namespace {
prosper::gpu::TextureHeapStore* heap_store() {
    return prosper::test::render_vk_ctx().texture_heap.get();
}

VkSamplerAddressMode address_mode(uint32_t clamp) {   // SQ_TEX_CLAMP
    switch (clamp) {
        case 0: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case 1: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 6:
        case 7: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

// Those of the run, whose device has `store`.
TextureHeapContents& contents_of(prosper::gpu::TextureHeapStore& store) {
    static TextureHeapContents contents(store, &prosper::test::backend_native_bc_sampled_supported);
    return contents;
}
}   // namespace

bool heap_texture_is_read(uint64_t address) {
    prosper::gpu::TextureHeapStore* const store = heap_store();
    return store && contents_of(*store).reads(address);
}

bool refresh_texture_heap(uint32_t region, uint64_t span, bool drawn) {
    prosper::gpu::TextureHeapStore* const store = heap_store();
    if (!store) return false;
    TextureHeapContents& contents = contents_of(*store);
    contents.refresh(region, span, drawn);
    note_stale_heap_textures(contents);
    return true;
}

VkSamplerCreateInfo guest_sampler(const prosper::gpu::ShaderResource& resource, float max_lod_bias,
                                  bool integer_texels, bool compares) {
    const auto filter = [&](bool linear) {
        return linear && !integer_texels ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    };
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = filter(resource.mag_filter);
    info.minFilter = filter(resource.min_filter);
    // Without the LOD terms Vulkan clamps every explicit level to zero, so a program that samples
    // level N silently read the base level.
    info.mipmapMode = resource.mip_filter && !integer_texels ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                                                             : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.minLod = resource.min_lod;
    info.maxLod = std::max(resource.min_lod, resource.max_lod);
    info.mipLodBias = std::clamp(resource.lod_bias, -max_lod_bias, max_lod_bias);
    info.addressModeU = address_mode(resource.addr_uvw[0]);
    info.addressModeV = address_mode(resource.addr_uvw[1]);
    info.addressModeW = address_mode(resource.addr_uvw[2]);
    info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    info.compareEnable = compares ? VK_TRUE : VK_FALSE;
    info.compareOp = static_cast<VkCompareOp>(resource.depth_compare_func & 0x7u);
    return info;
}

std::optional<HeapSampler> dispatch_heap_sampler(const prosper::gpu::ShaderResource& heap,
                                                 float max_lod_bias) {
    // Apart from the draws' numbers: a dispatch between two draws may follow a write of the CPU.
    static uint64_t dispatches = 0;
    if (!refresh_texture_heap(heap.heap_region, uint64_t{1} << 63u | ++dispatches, false))
        return std::nullopt;
    const VkSamplerCreateInfo info = guest_sampler(heap, max_lod_bias, false, false);
    const std::tuple key{info.magFilter,    info.minFilter,    info.mipmapMode,
                         info.minLod,       info.maxLod,       info.mipLodBias,
                         info.addressModeU, info.addressModeV, info.addressModeW};
    static std::map<std::remove_const_t<decltype(key)>, VkSampler> samplers;   // a few dozen
    auto found = samplers.find(key);
    if (found == samplers.end()) {
        VkSampler sampler = VK_NULL_HANDLE;
        if (vkCreateSampler(prosper::test::render_vk_ctx().dev, &info, nullptr, &sampler) !=
            VK_SUCCESS)
            return std::nullopt;
        found = samplers.emplace(key, sampler).first;
    }
    return HeapSampler{found->second, heap_store()->nothing()};
}

std::array<VkDescriptorSetLayout, 4> heap_pipeline_set_layouts(VkDescriptorSetLayout own) {
    static_assert(prosper::gpu::kTextureHeapDescriptorSet == 3);
    const prosper::gpu::TextureHeapStore& store = *heap_store();
    return {own, store.empty_layout(), store.empty_layout(), store.layout()};
}

void bind_dispatch_texture_heap(VkCommandBuffer commands, VkPipelineLayout layout) {
    prosper::gpu::bind_texture_heap(commands, *heap_store(), layout,
                                    VK_PIPELINE_BIND_POINT_COMPUTE);
}

}   // namespace prosper::frontend::submit_renderer
