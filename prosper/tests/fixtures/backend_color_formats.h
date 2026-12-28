// backend_color_formats.h -- the host Vulkan format the renderer gives each guest colour/texture
// format, and the byte and numeric-class arithmetic that follows from it. Moved verbatim out of
// render_runner.h (which includes this inside the same namespace) so the format tables can be read
// and extended in one place.
#pragma once

#include "gpu/recompiler/spirv_dual_source.hpp"
#include "gpu/texture/srgb_views_vk.hpp"
#include "gpu/resources/shader_resources.hpp"   // SpirvImageNumericClass
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>

namespace prosper::test {

// Block-compressed sampled formats the backend carries natively: guest BCn blocks are copied
// straight into the staging buffer instead of being decoded to RGBA8 on the CPU. These are
// SAMPLED-texture formats only -- never a colour target, storage image or blit destination.
// Returns the bytes of one 4x4 block, or 0 for every non-block format.
inline uint32_t backend_block_compressed_bytes(VkFormat format) {
    switch (format) {
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
        case VK_FORMAT_BC4_SNORM_BLOCK: return 8u;
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
        case VK_FORMAT_BC5_SNORM_BLOCK:
        case VK_FORMAT_BC6H_UFLOAT_BLOCK:
        case VK_FORMAT_BC6H_SFLOAT_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK: return 16u;
        default: return 0u;
    }
}

inline constexpr VkFormat kBackendBlockCompressedFormats[] = {
    VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK,
    VK_FORMAT_BC4_UNORM_BLOCK,      VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC6H_UFLOAT_BLOCK,
    VK_FORMAT_BC7_UNORM_BLOCK,      VK_FORMAT_BC4_SNORM_BLOCK, VK_FORMAT_BC5_SNORM_BLOCK,
    VK_FORMAT_BC6H_SFLOAT_BLOCK};

// Integer colour formats (#4703). Each one the guest's CB can name (vk_color_format) is kept as
// an integer attachment of the SAME signedness, never folded into RGBA8 UNORM: an integer value
// has no UNORM encoding (Kena's lighting-channel 1 stored as 0), and the fragment module declares
// its output uvec4/ivec4 from the guest format (gpu/state/fragment_export_state.hpp), which Vulkan
// requires to match the attachment. BGRA / A2R10G10B10 orders are held in the RGBA / A2B10G10R10
// order, the same canonicalization as B8G8R8A8_UNORM, and sampled views compose the swap the same
// way.
// Returns VK_FORMAT_UNDEFINED for every format that is not an integer colour format.
inline VkFormat backend_integer_color_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT: return format;
        case VK_FORMAT_B8G8R8A8_UINT: return VK_FORMAT_R8G8B8A8_UINT;
        case VK_FORMAT_B8G8R8A8_SINT: return VK_FORMAT_R8G8B8A8_SINT;
        case VK_FORMAT_A2R10G10B10_UINT_PACK32: return VK_FORMAT_A2B10G10R10_UINT_PACK32;
        default: return VK_FORMAT_UNDEFINED;
    }
}

// S# BORDER_COLOR_TYPE. A custom colour (3) is not supported and reads opaque black.
inline VkBorderColor backend_border_color(uint32_t type, bool integer) {
    switch (type) {
        case 1:
        case 3:
            return integer ? VK_BORDER_COLOR_INT_OPAQUE_BLACK : VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        case 2:
            return integer ? VK_BORDER_COLOR_INT_OPAQUE_WHITE : VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        default:
            return integer ? VK_BORDER_COLOR_INT_TRANSPARENT_BLACK
                           : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
}

inline VkFormat backend_color_format(VkFormat format) {
    if (backend_block_compressed_bytes(format) != 0u) return format;
    if (const VkFormat integer = backend_integer_color_format(format);
        integer != VK_FORMAT_UNDEFINED)
        return integer;
    if (format == VK_FORMAT_R16_SFLOAT || format == VK_FORMAT_R16G16_SFLOAT ||
        format == VK_FORMAT_R16G16B16A16_SFLOAT || format == VK_FORMAT_B10G11R11_UFLOAT_PACK32)
        return format;
    // Kept at the guest's precision: UE4 renders its motion vectors into R16G16_UNORM.
    if (format == VK_FORMAT_R16_UNORM || format == VK_FORMAT_R16G16_UNORM ||
        format == VK_FORMAT_R16G16B16A16_UNORM || format == VK_FORMAT_A2B10G10R10_UNORM_PACK32)
        return format;
    // Its red and blue are exchanged, like those of B8G8R8A8.
    if (format == VK_FORMAT_A2R10G10B10_UNORM_PACK32) return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    if (format == VK_FORMAT_R8_UNORM) return VK_FORMAT_R8_UNORM;
    if (format == VK_FORMAT_R8G8_UNORM) return VK_FORMAT_R8G8_UNORM;
    if (format == VK_FORMAT_R32G32B32A32_SFLOAT) return VK_FORMAT_R32G32B32A32_SFLOAT;
    // Unity's 1x1 exposure texture: both channels leave 0..1.
    if (format == VK_FORMAT_R32G32_SFLOAT) return VK_FORMAT_R32G32_SFLOAT;
    if (format == VK_FORMAT_R32_SFLOAT) return VK_FORMAT_R32_SFLOAT;
    return VK_FORMAT_R8G8B8A8_UNORM;
}

// The guest format a pass writes its colour target `slot` in. All draws of a pass agree on
// whether it is sRGB (mrt_same_color_pass).
template <typename Draws>
VkFormat backend_guest_target_format(const Draws& draws, uint32_t slot) {
    for (const auto& draw : draws) {
        if (!draw.ps) continue;
        uint32_t raw = draw.ps->color_targets[slot].format;
        if (slot == 0 && !raw) raw = draw.ps->color0_format;
        if (slot == 1 && !raw) raw = draw.ps->color1_format;
        if (raw) return static_cast<VkFormat>(raw);
    }
    return VK_FORMAT_UNDEFINED;
}

// The format the target is written through. `held` is the format of the image, whose bytes are the
// guest's: an sRGB target encodes what the shader exports and blends in linear light.
template <typename Draws>
VkFormat backend_attachment_format(const Draws& draws, uint32_t slot, VkFormat held) {
    if (!prosper::gpu::guest_target_is_srgb(backend_guest_target_format(draws, slot))) return held;
    const VkFormat srgb = prosper::gpu::srgb_view_format(held);
    return srgb == VK_FORMAT_UNDEFINED ? held : srgb;
}

// May the renderer build the lower levels of a sampled target of this format by blitting?
inline bool backend_generates_mips_in(VkPhysicalDevice device, VkFormat format) {
    if (format == VK_FORMAT_R8G8B8A8_UNORM) return true;
    if (format != VK_FORMAT_R8_UNORM && format != VK_FORMAT_R8G8_UNORM &&
        format != VK_FORMAT_R16_SFLOAT && format != VK_FORMAT_R16G16_SFLOAT &&
        format != VK_FORMAT_R16G16B16A16_SFLOAT && format != VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
        format != VK_FORMAT_R16_UNORM && format != VK_FORMAT_R16G16_UNORM &&
        format != VK_FORMAT_R16G16B16A16_UNORM && format != VK_FORMAT_A2B10G10R10_UNORM_PACK32)
        return false;
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(device, format, &properties);
    constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                                              VK_FORMAT_FEATURE_BLIT_DST_BIT |
                                              VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return (properties.optimalTilingFeatures & required) == required;
}

// Bytes per TEXEL. A block-compressed format has no per-texel size, so it answers 0: every caller
// that can see a BC texture must size it with backend_texture_bytes() instead, and a caller that
// was missed fails closed (its `!bpp` guard) rather than over- or under-running a buffer.
inline uint32_t backend_color_bytes_per_pixel(VkFormat format) {
    format = backend_color_format(format);
    if (backend_block_compressed_bytes(format) != 0u) return 0u;
    switch (format) {
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
        case VK_FORMAT_R32G32B32A32_SFLOAT: return 16u;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT: return 8u;
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8_SINT: return 2u;
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT: return 1u;
        default: return 4u;
    }
}

// Bytes of a width x height x depth x layers texture at one mip level, block-granular for a BC
// format (ceil(w/4) * ceil(h/4) blocks per slice) and texel-granular otherwise. This is exactly the
// tightly packed buffer layout vkCmdCopyBufferToImage reads with bufferRowLength = 0 and
// bufferImageHeight = 0. Saturates to UINT64_MAX on overflow so a caller's size check refuses it.
inline uint64_t backend_texture_bytes(VkFormat format, uint32_t width, uint32_t height,
                                      uint32_t depth = 1u, uint32_t layers = 1u) {
    const uint32_t block = backend_block_compressed_bytes(backend_color_format(format));
    uint64_t result = block ? block : backend_color_bytes_per_pixel(format);
    const uint64_t factors[4] = {block ? (uint64_t(width) + 3u) / 4u : uint64_t(width),
                                 block ? (uint64_t(height) + 3u) / 4u : uint64_t(height),
                                 std::max<uint64_t>(depth, 1u), std::max<uint64_t>(layers, 1u)};
    for (const uint64_t factor : factors) {
        if (factor && result > UINT64_MAX / factor) return UINT64_MAX;
        result *= factor;
    }
    return result;
}

// Bytes of levels [0, levels) of a 2D or 3D chain, each level tightly packed at max(w>>L,1) x
// max(h>>L,1) x max(d>>L,1) and concatenated level 0 first: the staging layout of FrameResource::uploaded_mip_levels.
inline uint64_t backend_texture_chain_bytes(VkFormat format, uint32_t width, uint32_t height,
                                            uint32_t levels, uint32_t depth = 1) {
    uint64_t total = 0;
    for (uint32_t level = 0; level < std::max(levels, 1u); ++level) {
        const uint64_t bytes =
            backend_texture_bytes(format, std::max(width >> level, 1u),
                                  std::max(height >> level, 1u), std::max(depth >> level, 1u));
        if (bytes == UINT64_MAX || total > UINT64_MAX - bytes) return UINT64_MAX;
        total += bytes;
    }
    return total;
}

inline prosper::gpu::SpirvImageNumericClass backend_image_numeric_class(VkFormat format) {
    using NumericClass = prosper::gpu::SpirvImageNumericClass;
    if (backend_block_compressed_bytes(backend_color_format(format)) != 0u)
        return NumericClass::Float;
    switch (backend_color_format(format)) {
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32B32A32_UINT: return NumericClass::Uint;
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32A32_SINT: return NumericClass::Sint;
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return NumericClass::Float;
        default: return NumericClass::Unknown;
    }
}

// An integer attachment cannot blend (Vulkan requires blendEnable = VK_FALSE without
// FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND), and hardware ignores CB blending for integer formats too.
inline bool backend_dual_source(const VkPipelineColorBlendAttachmentState& blend) {
    using prosper::gpu::blend_factor_reads_second_color;
    return blend.blendEnable && (blend_factor_reads_second_color(blend.srcColorBlendFactor) ||
                                 blend_factor_reads_second_color(blend.dstColorBlendFactor) ||
                                 blend_factor_reads_second_color(blend.srcAlphaBlendFactor) ||
                                 blend_factor_reads_second_color(blend.dstAlphaBlendFactor));
}

inline bool backend_color_format_is_integer(VkFormat format) {
    return backend_integer_color_format(format) != VK_FORMAT_UNDEFINED;
}

// A VkClearColorValue is read as float32, uint32 or int32 by the attachment's numeric class. The
// renderer carries every clear as floats (decode_clear_color, or the opaque-black default), so an
// integer attachment receives the same VALUES as integers rather than the floats' bit patterns: the
// default alpha of 1.0f would otherwise clear to 0x3f800000 (#4703).
inline VkClearColorValue backend_clear_color_value(VkFormat format, const float (&rgba)[4]) {
    VkClearColorValue value{};
    const auto numeric = backend_image_numeric_class(format);
    for (int i = 0; i < 4; ++i) {
        const float v = rgba[i] != rgba[i] ? 0.0f : rgba[i];
        if (numeric == prosper::gpu::SpirvImageNumericClass::Uint)
            value.uint32[i] = v <= 0.0f ? 0u : v >= 4294967295.0f ? UINT32_MAX : uint32_t(v);
        else if (numeric == prosper::gpu::SpirvImageNumericClass::Sint)
            value.int32[i] = v <= -2147483648.0f  ? INT32_MIN
                             : v >= 2147483647.0f ? INT32_MAX
                                                  : int32_t(v);
        else
            value.float32[i] = rgba[i];
    }
    return value;
}
}   // namespace prosper::test
