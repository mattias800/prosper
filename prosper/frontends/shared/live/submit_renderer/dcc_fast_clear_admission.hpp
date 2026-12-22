// dcc_fast_clear_admission.hpp -- may this sampled surface be materialized from its DCC clear code?
//
// The component/format/kind rule lives in gfx10_dcc_fast_clear_admits (src/gpu/texture/tile.cpp,
// unit-tested there). This wrapper only supplies the metadata kind, asked of the guest's own
// descriptor, and only for narrow surfaces so the common four-component path pays nothing.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_compute.hpp"

namespace prosper::frontend {

// VK_FORMAT_R8G8B8A8_UNORM; Vulkan enum values are fixed by the specification. Kept as a number so
// this header does not pull in the Vulkan headers.
inline constexpr uint32_t kDecodedRgba8Format = 37u;

// `decoded_format` is the VkFormat the sampled upload decodes to.
inline bool dcc_fast_clear_admitted(const prosper::gpu::ShaderResource& r,
                                    uint32_t decoded_format) {
    const bool decoded_rgba8 = decoded_format == kDecodedRgba8Format;
    if (r.num_components >= 3u) return true;   // the kind is asked only of narrow surfaces
    const auto kind =
        prosper::gpu::classify_compression_metadata_kind(prosper::gpu::MetadataKindRequest{
            r.metadata_addr, r.gpu_addr, r.format, r.num_components, r.img_dim});
    const bool never_depth = prosper::gpu::gfx10_dcc_format_never_depth(r.format);
    return prosper::gpu::gfx10_dcc_fast_clear_admits(
        r.num_components, decoded_rgba8, kind == prosper::gpu::CompressionMetadataKind::Dcc,
        kind == prosper::gpu::CompressionMetadataKind::Htile, never_depth);
}

// Materializes a surface whose clear value lives in its base (code 0x10) as RGBA8, converting the one
// texel like the metadata-only clear codes: absent colour channels read 0 and absent alpha 1.
inline bool dcc_clear_from_base_rgba8(const prosper::gpu::ShaderResource& r,
                                      const std::vector<uint8_t>& metadata, const uint8_t* base,
                                      size_t base_bytes, std::vector<uint8_t>& rgba) {
    const uint32_t components = r.num_components ? r.num_components : 1u;
    std::array<uint8_t, 16> texel{};
    if (components > 4u || !prosper::gpu::gfx10_dcc_clear_from_base(
                               texel.data(), prosper::gpu::data_format_bytes(r.format) * components,
                               metadata.data(), metadata.size(), base, base_bytes))
        return false;
    std::array<uint8_t, 4> pixel{0, 0, 0, 255};
    if (r.format == prosper::gpu::DataFormat::Float16)
        sampled_float16_to_unorm8_range(texel.data(), components, 1, pixel.data());
    else
        std::copy_n(texel.begin(), components, pixel.begin());
    for (size_t i = 0; i + 4 <= rgba.size(); i += 4) std::memcpy(&rgba[i], pixel.data(), 4);
    return true;
}
// Whether the guest view is one that decode covers. Checked before the base is read.
inline bool dcc_clear_from_base_shape(const prosper::gpu::ShaderResource& r,
                                      uint32_t decoded_format,
                                      const std::vector<uint8_t>& metadata) {
    return !metadata.empty() && metadata[0] == prosper::gpu::kGfx10DccClearFromBase &&
           decoded_format == kDecodedRgba8Format && r.img_dim == 1u && r.depth <= 1u &&
           !r.in_mip_tail &&
           (r.format == prosper::gpu::DataFormat::Float16 ||
            r.format == prosper::gpu::DataFormat::Unorm8);
}

}   // namespace prosper::frontend
