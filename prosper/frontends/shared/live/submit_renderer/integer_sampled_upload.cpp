#include "shared/live/submit_renderer/integer_sampled_upload.hpp"
#include "gpu/capture/color_target_formats.hpp"
#include "gpu/resources/linear_row_pitch.hpp"
#include "gpu/resources/volume_chain_upload.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_target_format.hpp"
#include "shared/live/submit_renderer/image_resources.hpp"
#include "shared/live/submit_renderer/native_texel_format.hpp"
#include "shared/live/submit_renderer/volume_chain_levels.hpp"
#include "shared/live/uint10_11_11_upload.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <tuple>

namespace prosper::frontend::submit_renderer {
using prosper::gpu::DataFormat;
using prosper::gpu::ShaderResource;
using NumericClass = prosper::gpu::SpirvImageNumericClass;

VkFormat integer_sampled_format(const ShaderResource& r,
                                const prosper::gpu::SpirvDescriptorBinding& binding) {
    const bool plain = r.cls == prosper::gpu::ResourceClass::Texture && r.sample_count <= 1u &&
                       (r.img_dim == 1u || r.img_dim == 2u || r.img_dim == 5u);
    if (!plain || binding.kind != prosper::gpu::SpirvDescriptorKind::CombinedImageSampler ||
        binding.image_numeric_class != NumericClass::Uint || binding.image_multisampled)
        return VK_FORMAT_UNDEFINED;
    const uint32_t components = r.num_components ? r.num_components : 1u;
    const auto pick = [components](VkFormat one, VkFormat two, VkFormat four) {
        return components == 1u   ? one
               : components == 2u ? two
               : components == 4u ? four
                                  : VK_FORMAT_UNDEFINED;
    };
    switch (r.format) {
        case DataFormat::Uint8:
            return pick(VK_FORMAT_R8_UINT, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8B8A8_UINT);
        case DataFormat::Uint16:
            return pick(VK_FORMAT_R16_UINT, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16B16A16_UINT);
        case DataFormat::Uint32:
            return pick(VK_FORMAT_R32_UINT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32B32A32_UINT);
        case DataFormat::Uint2_10_10_10:
            return pick(VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
                        VK_FORMAT_A2B10G10R10_UINT_PACK32);
        case DataFormat::Uint10_11_11:   // no native equal: widened by the upload
            return components == 3u ? VK_FORMAT_R16G16B16A16_UINT : VK_FORMAT_UNDEFINED;
        default: return VK_FORMAT_UNDEFINED;
    }
}

namespace {
bool read_as_tiled(const ShaderResource& r) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one cached read of a process-start setting
    return prosper::gpu::tile_mode_is_tiled(r.tile_mode) && !PROSPER_ENV_VALUE("PROSPER_NODETILE");
}

void read_tiled(const ShaderResource& r, uint64_t address, uint32_t bpt, const bool& no_direct,
                std::vector<uint8_t>& texels) {
    const bool volume = r.img_dim == 2u;
    const size_t bytes =
        volume ? prosper::gpu::volume_source_bytes(r, bpt)
               : prosper::gpu::tiled_surface_bytes(r.width, r.height, r.tile_mode, 0, bpt);
    DecodeScratchPool::Lease lease;
    size_t got = 0;
    const uint8_t* guest = stage_tiled_shader_resource(r, no_direct, lease, address, bytes, got);
    if (volume || r.in_mip_tail || got < bytes ||
        !prosper::gpu::detile_writes_whole_destination(r.tile_mode, bpt))
        std::fill(texels.begin(), texels.end(), uint8_t{0});
    if (volume)
        decode_volume_level_zero(texels.data(), texels.size(), guest, got, r, bpt);
    else if (r.in_mip_tail)
        prosper::gpu::detile_surface_level(texels.data(), guest, got, r.width, r.height,
                                           r.tile_mode, bpt, r.mip_tail_x, r.mip_tail_y);
    else
        prosper::gpu::detile_surface(texels.data(), guest, r.width, r.height, r.tile_mode, 0, bpt);
}

// Level zero in the guest's own texels.
size_t read_guest_texels(const ShaderResource& r, uint64_t address, uint32_t bpt,
                         const bool& no_direct, std::vector<uint8_t>& texels) {
    if (read_as_tiled(r)) {
        read_tiled(r, address, bpt, no_direct, texels);
        return 0;
    }
    // Linear rows sit at the padded pitch, except in a volume, which other formats read tight too.
    const size_t row = size_t{r.width} * bpt;
    const size_t pitch =
        r.img_dim == 2u ? 0u : prosper::gpu::padded_linear_row_pitch(r, r.width, bpt);
    if (!pitch) {
        const size_t got = copy_shader_resource(r, texels.data(), address, texels.size());
        std::fill(texels.begin() + static_cast<std::ptrdiff_t>(got), texels.end(), uint8_t{0});
        return reads_guest_texels_unchanged(r) ? got : 0;
    }
    std::fill(texels.begin(), texels.end(), uint8_t{0});
    for (uint32_t y = 0; y < r.height; ++y)
        (void)copy_shader_resource(r, texels.data() + y * row, address + y * pitch, row);
    return 0;
}

NumericClass numeric_class_of(VkFormat bound) {
    prosper::gpu::LiveTargetPixelFormat live{};
    if (!prosper::frontend::live_target_pixel_format_from_vk(bound, live))
        return NumericClass::Float;   // block-compressed and other sampled-only formats
    const auto& row = *prosper::gpu::color_target_format(live);
    return prosper::gpu::color_target_is_sint(row)      ? NumericClass::Sint
           : prosper::gpu::color_target_is_integer(row) ? NumericClass::Uint
                                                        : NumericClass::Float;
}
}   // namespace

bool reads_guest_texels_unchanged(const ShaderResource& r) {
    return !read_as_tiled(r) && !r.in_mip_tail && r.img_dim != 2u &&
           r.format != DataFormat::Uint10_11_11 &&
           !prosper::gpu::padded_linear_row_pitch(r, r.width, guest_texel_bytes(r));
}

size_t read_native_texels(const ShaderResource& r, uint64_t address, uint32_t bpt,
                          const bool& no_direct, std::vector<uint8_t>& texels) {
    if (r.format == DataFormat::Uint10_11_11) {
        std::vector<uint8_t> words(texels.size() / 2u);
        read_guest_texels(r, address, 4u, no_direct, words);
        widen_uint10_11_11(words.data(), words.size() / 4u, texels.data());
        return 0;
    }
    return read_guest_texels(r, address, bpt, no_direct, texels);
}

void clear_integer_sampled_texels(const ShaderResource& r, uint8_t code, uint32_t bpt,
                                  std::vector<uint8_t>& texels) {
    const uint32_t components = r.num_components ? r.num_components : 1u;
    const uint8_t color = (code & 0x80u) ? 0xffu : 0u, alpha = (code & 0x40u) ? 0xffu : 0u;
    if (r.format == DataFormat::Uint2_10_10_10) {
        const uint32_t word = (color ? 0x3fffffffu : 0u) | (alpha ? 0xc0000000u : 0u);
        for (size_t t = 0; t + 4u <= texels.size(); t += 4u)
            std::memcpy(texels.data() + t, &word, 4u);
        return;
    }
    if (r.format == DataFormat::Uint10_11_11) {
        const std::vector<uint8_t> words(texels.size() / 2u, color);
        widen_uint10_11_11(words.data(), words.size() / 4u, texels.data());
        return;
    }
    std::fill(texels.begin(), texels.end(), color);
    if (components != 4u || alpha == color) return;
    const size_t channel = bpt / 4u, at = r.alpha_is_on_msb ? 3u * channel : 0u;
    for (size_t t = 0; t + bpt <= texels.size(); t += bpt)
        std::fill_n(texels.begin() + static_cast<std::ptrdiff_t>(t + at), channel, alpha);
}

bool draw_reads_guest_memory_instead(VkFormat held, bool guest_memory_current,
                                     const prosper::gpu::SpirvDescriptorBinding& binding) {
    prosper::gpu::LiveTargetPixelFormat format{};
    return guest_memory_current && binding.image_numeric_class == NumericClass::Uint &&
           prosper::frontend::live_target_pixel_format_from_vk(held, format) &&
           prosper::frontend::live_target_is_wide_unorm(format);
}

bool report_sampled_class_mismatch(const ShaderResource& r,
                                   const prosper::gpu::SpirvDescriptorBinding& binding,
                                   VkFormat bound, VkImageAspectFlags depth_stencil_plane,
                                   uint64_t shader_identity) {
    if (binding.kind != prosper::gpu::SpirvDescriptorKind::CombinedImageSampler) return false;
    const NumericClass declared = binding.image_numeric_class;
    const NumericClass held = depth_stencil_plane == VK_IMAGE_ASPECT_STENCIL_BIT
                                  ? NumericClass::Uint
                              : depth_stencil_plane ? NumericClass::Float
                                                    : numeric_class_of(bound);
    if (declared == held || declared == NumericClass::Unknown) return false;
    const bool integers_of_floats = declared == NumericClass::Uint && held == NumericClass::Float;
    static std::mutex mutex;
    static std::set<std::tuple<uint64_t, uint32_t, uint32_t, uint32_t>> seen;
    {
        const std::scoped_lock lock(mutex);
        if (seen.size() >= 256u || !seen.emplace(shader_identity, static_cast<uint32_t>(r.format),
                                                 r.num_components, static_cast<uint32_t>(bound))
                                        .second)
            return integers_of_floats;
    }
    const auto name = [](NumericClass c) {
        return c == NumericClass::Uint ? "uint" : c == NumericClass::Sint ? "sint" : "float";
    };
    std::fprintf(stderr,
                 "[render] sampled texture class mismatch: shader=0x%016llx binding=%u "
                 "addr=0x%llx fmt=%u x%u %ux%ux%u dim=%u declares %s but the bound image is %s "
                 "(VkFormat %d%s) -- %s\n",
                 static_cast<unsigned long long>(shader_identity), r.binding,
                 static_cast<unsigned long long>(r.gpu_addr), static_cast<unsigned>(r.format),
                 r.num_components, r.width, r.height, r.depth, r.img_dim, name(declared),
                 name(held), static_cast<int>(bound),
                 depth_stencil_plane ? ", depth-stencil target" : "",
                 integers_of_floats ? "the draw is dropped" : "the shader reads undefined values");
    return integers_of_floats;
}

}   // namespace prosper::frontend::submit_renderer
