// A pixel or vertex shader's unsigned integer texture, uploaded as the guest's own texels.
#pragma once
#include "gpu/resources/shader_resources.hpp"
#include <vulkan/vulkan.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prosper::frontend::submit_renderer {

// The Vulkan format that holds the guest's texels unchanged, or VK_FORMAT_UNDEFINED when the upload
// does not cover this view: a cube, a multisampled image, or a format without a native equal.
VkFormat integer_sampled_format(const prosper::gpu::ShaderResource& resource,
                                const prosper::gpu::SpirvDescriptorBinding& binding);

// Reads level zero of a 2D or 3D texture into `texels`, tightly packed. Guest bytes that cannot be
// read are zero. Returns how many bytes it read when `texels` is a plain copy of the guest's memory
// (reads_guest_texels_unchanged), else 0.
size_t read_native_texels(const prosper::gpu::ShaderResource& resource, uint64_t address,
                          uint32_t bytes_per_texel, const bool& no_direct_source,
                          std::vector<uint8_t>& texels);
bool reads_guest_texels_unchanged(const prosper::gpu::ShaderResource& resource);

// Fills `texels` with the value of a uniform DCC clear code (0x00, 0x40, 0x80 or 0xc0). "One" is a
// channel's maximum, as in the RGBA8 form (gfx10_dcc_fast_clear_rgba8).
void clear_integer_sampled_texels(const prosper::gpu::ShaderResource& resource, uint8_t clear_code,
                                  uint32_t bytes_per_texel, std::vector<uint8_t>& texels);

// An integer view of a 16-bit UNORM target whose texels guest memory holds as well (a compute pass
// stored them through an integer view): the draw reads them there, because its sampler cannot use the
// renderer's UNORM image. `held` is the renderer's format of the target.
bool draw_reads_guest_memory_instead(VkFormat held, bool guest_memory_current,
                                     const prosper::gpu::SpirvDescriptorBinding& binding);
inline bool draw_reads_guest_memory_instead(const auto& surface,
                                            const prosper::gpu::SpirvDescriptorBinding& binding) {
    return draw_reads_guest_memory_instead(surface.format, surface.guest_memory_current, binding);
}

// One line per shader and guest format when the image bound to a sampled texture is not of the
// numeric class the shader declares. Vulkan leaves such a read undefined and reports nothing. True
// when the shader reads integers and the image holds a colour: nothing of the draw would be right.
// `depth_stencil_plane` is the plane of a depth-stencil target that is bound instead of a colour image,
// or 0: depth holds floats, stencil unsigned integers.
bool report_sampled_class_mismatch(const prosper::gpu::ShaderResource& resource,
                                   const prosper::gpu::SpirvDescriptorBinding& binding,
                                   VkFormat bound, VkImageAspectFlags depth_stencil_plane,
                                   uint64_t shader_identity);

}   // namespace prosper::frontend::submit_renderer
