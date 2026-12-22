// sampled_clear_texel.hpp -- the one texel a fully fast-cleared sampled image holds, in the layout
// the live compute backend uploads.
//
// A DCC plane that holds one clear code everywhere IS the image: every texel has the same value and
// the base bytes are not texels. The value comes from the code, or, for code 0x10, from the first
// texel of each 256-byte block of the base (gfx10_dcc_clear_from_base).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/compute/sampled_dcc_fast_clear.hpp"
#include "shared/live/live_compute.hpp"

namespace prosper::frontend {

struct SampledClearTexel {
    std::array<uint8_t, 4> bytes{};
    uint32_t size = 0;   // upload bytes per texel; 0 = the image is not a decodable clear
    uint8_t code = 0;
};

// Repeats the texel over `texels` upload texels. Never reads `upload`, which may be write-combined.
inline void fill_with_clear_texel(const SampledClearTexel& clear, uint8_t* upload, size_t texels) {
    std::array<uint8_t, 4096> pattern;
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = clear.bytes[i % clear.size];
    for (size_t left = texels * clear.size; left != 0;) {
        const size_t bytes = std::min(left, pattern.size());
        std::memcpy(upload, pattern.data(), bytes);
        upload += bytes;
        left -= bytes;
    }
}

// The same conversions the backend's ordinary guest-backed upload makes for these formats: one and
// two FP16 channels and RG8 stay native, R8 is broadcast, RGBA16F becomes RGBA8.
inline SampledClearTexel upload_texel(const prosper::gpu::ShaderResource& r, const uint8_t* texel,
                                      uint8_t code) {
    SampledClearTexel out{.code = code};
    const uint32_t components = r.num_components ? r.num_components : 1u;
    if (r.format == prosper::gpu::DataFormat::Float16 && components == 4u) {
        out.size = 4;
        sampled_float16_to_unorm8_range(texel, components, 1, out.bytes.data());
    } else if (r.format == prosper::gpu::DataFormat::Unorm8 && components == 1u) {
        out.size = 4;
        out.bytes.fill(texel[0]);
    } else {
        out.size = prosper::gpu::data_format_bytes(r.format) * components;
        std::memcpy(out.bytes.data(), texel, out.size);
    }
    return out;
}

// `read_base` returns the image's readable guest bytes, or null. It is called only when the clear
// value lives there, so an ordinary clear never touches the base allocation.
template <typename ReadBase>
SampledClearTexel
sampled_clear_texel(const prosper::gpu::ShaderResource& r, bool ordinary_guest_backed_sampled_view,
                    bool arrayed_sampled_view, bool disabled, const uint8_t* metadata,
                    size_t metadata_bytes, size_t base_bytes, ReadBase&& read_base) {
    using prosper::gpu::DataFormat;
    SampledClearTexel out;
    if (compute_sampled_dcc_fast_clear_rgba8(r, ordinary_guest_backed_sampled_view,
                                             arrayed_sampled_view, disabled, out.bytes.data(), 1,
                                             metadata, metadata_bytes, &out.code)) {
        out.size = 4;
        return out;
    }
    const uint32_t components = r.num_components ? r.num_components : 1u;
    if (disabled || !ordinary_guest_backed_sampled_view || arrayed_sampled_view || !metadata ||
        components == 3u || !compute_sampled_dcc_clear_shape(r) ||
        metadata_bytes != prosper::gpu::gpu_capture_dcc_metadata_footprint(r))
        return {};
    const uint8_t code = metadata[0];
    if ((code != 0x00 && code != 0xc0 && code != prosper::gpu::kGfx10DccClearFromBase) ||
        !std::all_of(metadata, metadata + metadata_bytes, [=](uint8_t c) { return c == code; }))
        return {};
    // The rule the graphics path applies to narrow surfaces (gfx10_dcc_fast_clear_admits): never a
    // plane known to be HTILE. Both formats admitted here are never depth views.
    if (prosper::gpu::classify_compression_metadata_kind(prosper::gpu::MetadataKindRequest{
            r.metadata_addr, r.gpu_addr, r.format, r.num_components, r.img_dim}) ==
        prosper::gpu::CompressionMetadataKind::Htile)
        return {};
    const uint32_t texel_bytes = prosper::gpu::data_format_bytes(r.format) * components;
    std::array<uint8_t, 8> texel{};
    if (code == prosper::gpu::kGfx10DccClearFromBase) {
        if (!prosper::gpu::gfx10_dcc_clear_from_base(texel.data(), texel_bytes, metadata,
                                                     metadata_bytes, read_base(), base_bytes))
            return {};
    } else if (code == 0xc0) {   // every channel 1.0
        if (r.format == DataFormat::Unorm8) {
            texel.fill(0xff);
        } else {
            for (size_t i = 1; i < texel.size(); i += 2) texel[i] = 0x3c;
        }
    }
    return upload_texel(r, texel.data(), code);
}

}   // namespace prosper::frontend
