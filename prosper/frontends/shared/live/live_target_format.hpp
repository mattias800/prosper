// live_target_format.hpp — the one place a LiveTargetPixelFormat is mapped onto anything else.
//
// The same defect has now cost two titles a whole render layer. Dead Cells (#773) lost an HDR
// lighting target because a renderer-owned surface was reuploaded as RGBA8; Syberia: Remastered
// loses its entire 3D menu scene because the compute write-back notifier described an
// R11G11B10_FLOAT write as VK_FORMAT_R8G8B8A8_UNORM, failed the mirror-identity check, and returned
// before republishing the RTT entry — so every later consumer sampled guest bytes prosper never
// wrote. Both were a two-way ternary over a three-member enum, whose `else` silently reports an
// unhandled member as RGBA8.
//
// Every mapping below is a `switch` with NO `default:` label. Together with `-Werror=switch` on the
// prosper_live_renderer target, adding a LiveTargetPixelFormat member becomes a BUILD FAILURE at
// each site that has to learn about it, instead of a silent RGBA8 fallback that only surfaces as a
// black frame in one game months later. The trailing `return` after each switch is the fail-closed
// answer for an out-of-range value cast into the enum; it is unreachable for a real enumerator and
// deliberately does not suppress -Wswitch the way a `default:` label would.
#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>

#include "gpu/capture/color_target_formats.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "shared/rtt/rtt_scale.hpp"

namespace prosper::frontend {

// #4291: a CB_COLOR ALT target holds BGRA guest bytes, and the renderer keeps it as canonical RGBA8.
// True exactly when that translation is in effect for (guest format, host image format).
constexpr bool live_target_component_order_bgra(VkFormat guest_format, VkFormat host_format) {
    return ((guest_format == VK_FORMAT_B8G8R8A8_UNORM || guest_format == VK_FORMAT_B8G8R8A8_SRGB) &&
            host_format == VK_FORMAT_R8G8B8A8_UNORM) ||
           (guest_format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 &&
            host_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
}

// The integer form of the same swap. Compute and captures refuse such a target; a DMA copy undoes it.
constexpr bool guest_format_is_bgra_integer(VkFormat guest_format) {
    return guest_format == VK_FORMAT_B8G8R8A8_UINT || guest_format == VK_FORMAT_B8G8R8A8_SINT;
}

// A T# DST_SEL is expressed in the guest's component order; translate it into the canonical host
// image's (SQ_SEL X <-> Z). Constants, G and A are unchanged. The graphics sampled path applies the
// same composition (render_runner.h, backend_sampled_component_swizzle).
constexpr uint32_t live_target_host_selector(uint32_t selector, bool component_order_bgra) {
    if (!component_order_bgra) return selector;
    return selector == 4u ? 6u : selector == 6u ? 4u : selector;
}

// A raw bit copy and a storage seed move components in the order they sit in, so a BGRA-as-RGBA
// target would arrive with R and B exchanged. The bit copy declines and takes the CPU snapshot,
// which live compute swaps into guest order (below). An RGBA8 storage seed is instead recorded through BgraSeedScratch (#4428). Only a
// sampled view can compose the swap into its selector (above).

// Copies the guest byte range [offset, offset + bytes) of a BGRA target held as canonical RGBA8:
// each byte comes from the canonical texel byte whose component lands at that guest byte, so the
// range may start and end mid-texel. The caller has bounded the range by the surface (#4686 N1).
inline void copy_canonical_rgba8_range_as_bgra(const uint8_t* canonical, uint64_t offset,
                                               uint32_t bytes, std::vector<uint8_t>& out) {
    out.resize(bytes);
    for (uint32_t k = 0; k < bytes; ++k) {
        const uint64_t i = offset + k;
        const uint64_t component = i & 3u;
        out[k] = canonical[i - component + (component == 0 ? 2 : component == 2 ? 0 : component)];
    }
}

// Converts canonical RGBA8 texels to the guest's BGRA byte order (the swap is its own inverse). A
// trailing partial texel is left alone; callers pass whole-image buffers.
inline void swap_rgba8_red_blue(std::vector<uint8_t>& pixels) {
    for (size_t i = 0; i + 3 < pixels.size(); i += 4) std::swap(pixels[i], pixels[i + 2]);
}

// Exchanges the two outer ten-bit fields of every packed word: A2R10G10B10 <-> A2B10G10R10.
inline uint32_t swap_rgb10a2_red_blue(uint32_t word) {
    return (word & 0xc00ffc00u) | ((word & 0x3ffu) << 20) | ((word >> 20) & 0x3ffu);
}
inline void swap_rgb10a2_red_blue(std::vector<uint8_t>& pixels) {
    for (size_t i = 0; i + 3 < pixels.size(); i += 4) {
        uint32_t word = 0;
        std::memcpy(&word, pixels.data() + i, sizeof(word));
        word = swap_rgb10a2_red_blue(word);
        std::memcpy(pixels.data() + i, &word, sizeof(word));
    }
}

// copy_canonical_rgba8_range_as_bgra for a target the guest keeps as A2R10G10B10.
inline void copy_canonical_rgb10a2_range_swapped(const uint8_t* canonical, uint64_t offset,
                                                 uint32_t bytes, std::vector<uint8_t>& out) {
    out.resize(bytes);
    for (uint32_t k = 0; k < bytes; ++k) {
        const uint64_t i = offset + k;
        uint32_t word = 0;
        std::memcpy(&word, canonical + (i & ~uint64_t{3}), sizeof(word));
        out[k] = static_cast<uint8_t>(swap_rgb10a2_red_blue(word) >> ((i & 3u) * 8u));
    }
}

// Gives a CPU snapshot of a target held in canonical order (above) the guest's own component order.
inline void restore_guest_component_order(prosper::gpu::LiveTargetSnapshot& snapshot) {
    if (!snapshot.component_order_bgra || !snapshot.pixels) return;
    const bool packed = snapshot.format == prosper::gpu::LiveTargetPixelFormat::Rgb10a2Unorm;
    if (!packed && snapshot.format != prosper::gpu::LiveTargetPixelFormat::Rgba8Unorm) return;
    auto guest_order = std::make_shared<std::vector<uint8_t>>(*snapshot.pixels);
    if (packed)
        swap_rgb10a2_red_blue(*guest_order);
    else
        swap_rgba8_red_blue(*guest_order);
    snapshot.pixels = std::move(guest_order);
}

// How one texel of the renderer's CPU snapshot is laid out. Conversion loops that implement a
// subset of the layouts branch on THIS rather than on "is it RGBA8, else assume FP16", so a new
// pixel format must be classified explicitly before it can reach a decoder that cannot read it.
enum class LiveTargetSourceLayout : uint8_t {
    Unorm8x4,
    Float16x4,
    PackedR11G11B10,
    Unorm8x1,
    Integer,   // the guest's own integer or wide UNORM texels, usable only byte for byte
    Float32x1,
    Unorm8x2,
    Float32x4,
    Float32x2,
    Float16x2,
    Float16x1,
};

constexpr LiveTargetSourceLayout live_target_source_layout(
    prosper::gpu::LiveTargetPixelFormat format) {
    switch (format) {
        case prosper::gpu::LiveTargetPixelFormat::Rgba8Unorm:
            return LiveTargetSourceLayout::Unorm8x4;
        case prosper::gpu::LiveTargetPixelFormat::Rgba16Float:
            return LiveTargetSourceLayout::Float16x4;
        case prosper::gpu::LiveTargetPixelFormat::R11G11B10Float:
            return LiveTargetSourceLayout::PackedR11G11B10;
        case prosper::gpu::LiveTargetPixelFormat::R8Unorm:
            return LiveTargetSourceLayout::Unorm8x1;
        case prosper::gpu::LiveTargetPixelFormat::R32Uint:
        case prosper::gpu::LiveTargetPixelFormat::R8Uint:
        case prosper::gpu::LiveTargetPixelFormat::Rg8Uint:
        case prosper::gpu::LiveTargetPixelFormat::Rgba8Uint:
        case prosper::gpu::LiveTargetPixelFormat::R16Uint:
        case prosper::gpu::LiveTargetPixelFormat::Rg16Uint:
        case prosper::gpu::LiveTargetPixelFormat::Rgba16Uint:
        case prosper::gpu::LiveTargetPixelFormat::Rg32Uint:
        case prosper::gpu::LiveTargetPixelFormat::Rgba32Uint:
        case prosper::gpu::LiveTargetPixelFormat::R8Sint:
        case prosper::gpu::LiveTargetPixelFormat::Rg8Sint:
        case prosper::gpu::LiveTargetPixelFormat::Rgba8Sint:
        case prosper::gpu::LiveTargetPixelFormat::R16Sint:
        case prosper::gpu::LiveTargetPixelFormat::Rg16Sint:
        case prosper::gpu::LiveTargetPixelFormat::Rgba16Sint:
        case prosper::gpu::LiveTargetPixelFormat::R32Sint:
        case prosper::gpu::LiveTargetPixelFormat::Rg32Sint:
        case prosper::gpu::LiveTargetPixelFormat::Rgba32Sint:
        case prosper::gpu::LiveTargetPixelFormat::Rgb10a2Uint:
        case prosper::gpu::LiveTargetPixelFormat::R16Unorm:
        case prosper::gpu::LiveTargetPixelFormat::Rg16Unorm:
        case prosper::gpu::LiveTargetPixelFormat::Rgba16Unorm:
        case prosper::gpu::LiveTargetPixelFormat::Rgb10a2Unorm:
            return LiveTargetSourceLayout::Integer;
        case prosper::gpu::LiveTargetPixelFormat::R32Float:
            return LiveTargetSourceLayout::Float32x1;
        case prosper::gpu::LiveTargetPixelFormat::Rg8Unorm:
            return LiveTargetSourceLayout::Unorm8x2;
        case prosper::gpu::LiveTargetPixelFormat::Rgba32Float:
            return LiveTargetSourceLayout::Float32x4;
        case prosper::gpu::LiveTargetPixelFormat::Rg32Float:
            return LiveTargetSourceLayout::Float32x2;
        case prosper::gpu::LiveTargetPixelFormat::Rg16Float:
            return LiveTargetSourceLayout::Float16x2;
        case prosper::gpu::LiveTargetPixelFormat::R16Float:
            return LiveTargetSourceLayout::Float16x1;
    }
    return LiveTargetSourceLayout::Unorm8x4;
}

// The exact backend VkFormat a live target of this pixel format is rendered, read back, sampled and
// cached as. This is the identity the RTT mirror check compares, so an approximate answer is worse
// than no answer: it silently invalidates a target that was correctly written.
constexpr VkFormat live_target_pixel_format_vk(prosper::gpu::LiveTargetPixelFormat format) {
    switch (format) {
        case prosper::gpu::LiveTargetPixelFormat::Rgba8Unorm:
            return VK_FORMAT_R8G8B8A8_UNORM;
        case prosper::gpu::LiveTargetPixelFormat::Rgba16Float:
            return VK_FORMAT_R16G16B16A16_SFLOAT;
        case prosper::gpu::LiveTargetPixelFormat::R11G11B10Float:
            return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        case prosper::gpu::LiveTargetPixelFormat::R8Unorm:
            return VK_FORMAT_R8_UNORM;
        case prosper::gpu::LiveTargetPixelFormat::R32Uint:
            return VK_FORMAT_R32_UINT;
        case prosper::gpu::LiveTargetPixelFormat::R32Float:
            return VK_FORMAT_R32_SFLOAT;
        case prosper::gpu::LiveTargetPixelFormat::Rg8Unorm:
            return VK_FORMAT_R8G8_UNORM;
        case prosper::gpu::LiveTargetPixelFormat::Rgba32Float:
            return VK_FORMAT_R32G32B32A32_SFLOAT;
        case prosper::gpu::LiveTargetPixelFormat::Rg32Float: return VK_FORMAT_R32G32_SFLOAT;
        case prosper::gpu::LiveTargetPixelFormat::Rg16Float:
            return VK_FORMAT_R16G16_SFLOAT;
        case prosper::gpu::LiveTargetPixelFormat::R16Float:
            return VK_FORMAT_R16_SFLOAT;
        case prosper::gpu::LiveTargetPixelFormat::R8Uint: return VK_FORMAT_R8_UINT;
        case prosper::gpu::LiveTargetPixelFormat::Rg8Uint: return VK_FORMAT_R8G8_UINT;
        case prosper::gpu::LiveTargetPixelFormat::Rgba8Uint: return VK_FORMAT_R8G8B8A8_UINT;
        case prosper::gpu::LiveTargetPixelFormat::R16Uint: return VK_FORMAT_R16_UINT;
        case prosper::gpu::LiveTargetPixelFormat::Rg16Uint: return VK_FORMAT_R16G16_UINT;
        case prosper::gpu::LiveTargetPixelFormat::Rgba16Uint: return VK_FORMAT_R16G16B16A16_UINT;
        case prosper::gpu::LiveTargetPixelFormat::Rg32Uint: return VK_FORMAT_R32G32_UINT;
        case prosper::gpu::LiveTargetPixelFormat::Rgba32Uint: return VK_FORMAT_R32G32B32A32_UINT;
        case prosper::gpu::LiveTargetPixelFormat::R8Sint: return VK_FORMAT_R8_SINT;
        case prosper::gpu::LiveTargetPixelFormat::Rg8Sint: return VK_FORMAT_R8G8_SINT;
        case prosper::gpu::LiveTargetPixelFormat::Rgba8Sint: return VK_FORMAT_R8G8B8A8_SINT;
        case prosper::gpu::LiveTargetPixelFormat::R16Sint: return VK_FORMAT_R16_SINT;
        case prosper::gpu::LiveTargetPixelFormat::Rg16Sint: return VK_FORMAT_R16G16_SINT;
        case prosper::gpu::LiveTargetPixelFormat::Rgba16Sint: return VK_FORMAT_R16G16B16A16_SINT;
        case prosper::gpu::LiveTargetPixelFormat::R32Sint: return VK_FORMAT_R32_SINT;
        case prosper::gpu::LiveTargetPixelFormat::Rg32Sint: return VK_FORMAT_R32G32_SINT;
        case prosper::gpu::LiveTargetPixelFormat::Rgba32Sint: return VK_FORMAT_R32G32B32A32_SINT;
        case prosper::gpu::LiveTargetPixelFormat::Rgb10a2Uint:
            return VK_FORMAT_A2B10G10R10_UINT_PACK32;
        case prosper::gpu::LiveTargetPixelFormat::R16Unorm: return VK_FORMAT_R16_UNORM;
        case prosper::gpu::LiveTargetPixelFormat::Rg16Unorm: return VK_FORMAT_R16G16_UNORM;
        case prosper::gpu::LiveTargetPixelFormat::Rgba16Unorm: return VK_FORMAT_R16G16B16A16_UNORM;
        case prosper::gpu::LiveTargetPixelFormat::Rgb10a2Unorm:
            return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    }
    return VK_FORMAT_UNDEFINED;
}

// Bytes per texel in the renderer's snapshot/backing for this format. Zero means "unknown", which
// every caller must treat as a decline rather than as a size.
constexpr uint32_t live_target_pixel_format_bytes(prosper::gpu::LiveTargetPixelFormat format) {
    const auto* row = prosper::gpu::color_target_format(format);
    return row ? row->bytes : 0u;
}

constexpr const char* live_target_pixel_format_name(prosper::gpu::LiveTargetPixelFormat format) {
    const auto* row = prosper::gpu::color_target_format(format);
    return row ? row->name : "unknown";
}

// Reverse direction. VkFormat is an open enumeration with hundreds of members, so this cannot be a
// -Wswitch-checked mapping; it instead fails closed on every format the live-target contract does
// not name. A caller that ignored the result and used the out-parameter anyway would reintroduce
// exactly the RGBA8-fallback bug, so the value is left untouched on failure.
constexpr bool live_target_pixel_format_from_vk(VkFormat vk_format,
                                                prosper::gpu::LiveTargetPixelFormat& format) {
    if (vk_format == VK_FORMAT_UNDEFINED) return false;
    for (const auto& row : prosper::gpu::kColorTargetFormats)
        if (live_target_pixel_format_vk(row.live) == vk_format) {
            format = row.live;
            return true;
        }
    return false;
}

// The format compute may read a renderer target as, given the guest's format and the host image's.
// An integer target the guest keeps in BGRA order is refused: the host holds it as RGBA, so its
// bytes are not the guest's, and only the UNORM form of that swap is undone for compute (#4291).
constexpr bool live_target_readable_format(VkFormat guest_format, VkFormat host_format,
                                           prosper::gpu::LiveTargetPixelFormat& format) {
    if (guest_format_is_bgra_integer(guest_format) ||
        guest_format == VK_FORMAT_A2R10G10B10_UINT_PACK32)
        return false;
    return live_target_pixel_format_from_vk(host_format, format);
}

// Bytes per texel of a guest view, packed or not; zero when the format has no known size.
inline uint32_t guest_view_texel_bytes(prosper::gpu::DataFormat view, uint32_t components) {
    const uint32_t packed = prosper::gpu::packed_image_texel_bytes(view);
    return packed ? packed : prosper::gpu::data_format_bytes(view) * (components ? components : 1u);
}

// The renderer keeps this target as the guest's own UNORM texels of more than eight bits a channel.
inline bool live_target_is_wide_unorm(prosper::gpu::LiveTargetPixelFormat target) {
    const auto* row = prosper::gpu::color_target_format(target);
    return row && (row->view == prosper::gpu::DataFormat::Unorm16 ||
                   row->view == prosper::gpu::DataFormat::Unorm2_10_10_10);
}

// Vulkan leaves rendering to, and blending in, some formats the renderer keeps up to the device. Names
// each one this device lacks: a pass that draws into it would be invalid. Returns how many.
inline uint32_t report_unrenderable_target_formats(VkPhysicalDevice device) {
    uint32_t missing = 0;
    for (const auto& row : prosper::gpu::kColorTargetFormats) {
        VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        const bool full_float = row.view == prosper::gpu::DataFormat::Float32;
        if (!full_float && !prosper::gpu::color_target_is_integer(row))
            needed |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(device, live_target_pixel_format_vk(row.live),
                                            &properties);
        if ((properties.optimalTilingFeatures & needed) == needed) continue;
        ++missing;
        std::fprintf(stderr,
                     "[render] ERROR: this GPU cannot draw %s %s render targets; draws into one "
                     "are invalid\n",
                     needed & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT ? "or blend in" : "into",
                     row.name);
    }
    return missing;
}

// The guest view covers exactly the bytes of one texel of an integer or wide UNORM target. The
// renderer keeps such a target as the guest's own texel bytes, so any view of the same size reads
// them as they are.
inline bool target_bytes_match(prosper::gpu::LiveTargetPixelFormat target,
                               prosper::gpu::DataFormat view, uint32_t components) {
    const auto* row = prosper::gpu::color_target_format(target);
    return row && prosper::gpu::color_target_keeps_bytes(*row) &&
           guest_view_texel_bytes(view, components) == row->bytes;
}

// Bytes per texel of a renderer-owned target's Vulkan format, or zero when the format is not one the
// live-target contract names (never a size: callers treat zero as "unknown, do not refuse").
constexpr uint32_t live_target_vk_format_bytes(VkFormat vk_format) {
    prosper::gpu::LiveTargetPixelFormat format{};
    return live_target_pixel_format_from_vk(vk_format, format)
               ? live_target_pixel_format_bytes(format) : 0u;
}

// Bytes per texel of a GUEST colour-target format (the raw CB format, not the renderer's canonical
// host storage). Host storage keeps the float formats on a short list, the wide UNORM formats and
// every integer format (#4703), and folds the rest -- the SNORM formats among
// them -- into RGBA8 (tests/fixtures/backend_color_formats.h). Zero for packed or unrecognised
// formats: unknown is never grounds to refuse.
constexpr uint32_t live_target_guest_format_bytes(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT: case VK_FORMAT_R8_SRGB:
            return 1u;
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT: case VK_FORMAT_R16_SFLOAT:
            return 2u;
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32_SFLOAT:
            return 4u;
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT:
            return 8u;
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            return 16u;
        default:
            return 0u;
    }
}

// Can the cached renderer-owned target at a sampled descriptor's base serve that descriptor? The
// extent must match (or be the configured render-scale reduction), and for a single-layer 2D target
// the descriptor's format must not need more bytes per texel than the GUEST target format
// (cached_guest_format; an unset one never refuses) stores: a larger view
// runs past what the renderer wrote, so the cache holds a stale occupant of reused memory (#4197,
// AC Black Flag Resynced: a 4-component 8-bit view over a 2-byte R16_FLOAT target). A volume keeps
// its own contract, and a zero size on either side never refuses.
constexpr bool live_rtt_serves_sampled_view(uint32_t requested_w, uint32_t requested_h,
                                            uint32_t cached_w, uint32_t cached_h,
                                            uint32_t render_scale, bool normalized_sampling,
                                            VkFormat cached_format, VkFormat cached_guest_format,
                                            uint32_t cached_volume_depth,
                                            uint32_t view_bytes_per_texel) {
    // No recorded guest format means no evidence about the guest's bytes per texel, so the footprint
    // rule does not apply and the target is admitted, as before #4648. The host format is NOT a
    // substitute: it is the renderer's canonical storage, which folds most guest formats into RGBA8,
    // and judging by it refused real views (an RGBA8-host target sampled through a Float32x4 view,
    // test_gpu_capture_render's dim-5 selected-address case). `cached_format` stays in the signature
    // for callers; only the guest format can ground a refusal.
    // CONFIDENCE: HIGH that an unset guest format is not refusal evidence; the #4197 refusal keeps
    // its guest format (R16_SFLOAT) and is unaffected.
    (void)cached_format;
    return rtt_sampled_extent_compatible(requested_w, requested_h, cached_w, cached_h,
                                         render_scale, normalized_sampling) &&
           (cached_volume_depth != 0u || cached_guest_format == VK_FORMAT_UNDEFINED ||
            rtt_sampled_texel_footprint_compatible(
                view_bytes_per_texel, live_target_guest_format_bytes(cached_guest_format)));
}

// Packed-HDR render targets can be the independently rendered levels of one sampled mip chain.
// The frontend therefore keeps each such target resident until the logical submit ends: otherwise
// ordinary LRU pressure can evict one middle level before the final consumer assembles the chain,
// and deriving the missing level with a linear blit changes the guest's custom downsample result.
// Keep this predicate exact rather than treating every four-byte target as interchangeable.
constexpr bool renderer_mip_target_requires_submit_retention(VkFormat format) {
    return format == VK_FORMAT_B10G11R11_UFLOAT_PACK32;
}

// #3204: may a storage view with this declaration take the renderer-owned target's texels? The view
// is the target's own, or the target keeps the guest's bytes and the view covers the same ones.
inline bool live_target_format_matches_declaration(prosper::gpu::LiveTargetPixelFormat target,
                                                   prosper::gpu::DataFormat declared,
                                                   uint32_t num_components) {
    const uint32_t components = num_components ? num_components : 1u;
    const auto* row = prosper::gpu::color_target_format(target);
    return row && ((row->view == declared && row->components == components) ||
                   target_bytes_match(target, declared, components));
}

// Whether a view reads the target in the format it was drawn in, and the renderer keeps it in that one.
// Only then does the image itself give the view what the guest's bytes would.
inline bool live_target_is_viewed_as_drawn(VkFormat guest, VkFormat host,
                                           prosper::gpu::DataFormat view, uint32_t components) {
    prosper::gpu::LiveTargetPixelFormat format;
    if (guest != host || !live_target_pixel_format_from_vk(guest, format)) return false;
    const auto* row = prosper::gpu::color_target_format(format);
    return row && row->view == view &&
           (row->components == components ||
            (view == prosper::gpu::DataFormat::Float10_11_11 && components == 4u));
}

// The renderer format an exact storage result of `r` is published in, if any.
inline std::optional<prosper::gpu::LiveTargetPixelFormat>
storage_target_format(const prosper::gpu::ShaderResource& r) {
    const uint32_t components = r.num_components ? r.num_components : 1;
    if (r.format == prosper::gpu::DataFormat::Unorm8 && components == 4)
        return prosper::gpu::LiveTargetPixelFormat::Rgba8Unorm;
    if (r.format == prosper::gpu::DataFormat::Float16 && components == 4)
        return prosper::gpu::LiveTargetPixelFormat::Rgba16Float;
    if (r.format == prosper::gpu::DataFormat::Float32 && components == 4)
        return prosper::gpu::LiveTargetPixelFormat::Rgba32Float;
    if (r.format == prosper::gpu::DataFormat::Float32 && components == 2)
        return prosper::gpu::LiveTargetPixelFormat::Rg32Float;
    if (r.format == prosper::gpu::DataFormat::Float10_11_11 && (components == 3 || components == 4))
        return prosper::gpu::LiveTargetPixelFormat::R11G11B10Float;
    if (r.format == prosper::gpu::DataFormat::Unorm8 && components == 1)
        return prosper::gpu::LiveTargetPixelFormat::R8Unorm;
    if (r.format == prosper::gpu::DataFormat::Unorm2_10_10_10 && components == 4)
        return prosper::gpu::LiveTargetPixelFormat::Rgb10a2Unorm;
    return std::nullopt;
}
} // namespace prosper::frontend
