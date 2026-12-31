#pragma once
// How a draw or a dispatch on the renderer's device gets at the images of a texture heap
// (gpu/resources/texture_heap.hpp). They are in one descriptor set for all heaps; the binding that the
// module has for the resource supplies the sampler only.
#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <optional>

namespace prosper::gpu {
struct ShaderResource;
}

namespace prosper::frontend::submit_renderer {

// Makes the images of the heap with `region` those that guest memory holds now, for the work submitted
// next. `span` changes when guest memory may have changed. False without a device that has heaps.
bool refresh_texture_heap(uint32_t region, uint64_t span, bool drawn = true);

// Whether work has read a texture of a heap that starts at `address`.
bool heap_texture_is_read(uint64_t address);

struct HeapSampler {
    VkSampler sampler = VK_NULL_HANDLE;   // kept for the run
    VkImageView view = VK_NULL_HANDLE;   // of a zero image, which nothing reads
};
// For a dispatch that reads `heap`: refreshes it, and returns what its binding holds.
std::optional<HeapSampler> dispatch_heap_sampler(const prosper::gpu::ShaderResource& heap,
                                                 float max_lod_bias);
// The set layouts of a compute pipeline whose module reads a heap. `own` is that of the module's set 0.
std::array<VkDescriptorSetLayout, 4> heap_pipeline_set_layouts(VkDescriptorSetLayout own);
void bind_dispatch_texture_heap(VkCommandBuffer commands, VkPipelineLayout layout);

// The sampler that the S# of `resource` describes. Vulkan cannot filter integer texels.
VkSamplerCreateInfo guest_sampler(const prosper::gpu::ShaderResource& resource, float max_lod_bias,
                                  bool integer_texels, bool compares);

}   // namespace prosper::frontend::submit_renderer
