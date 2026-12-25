// sampled_clear_color.hpp -- the one value a fully fast-cleared sampled image holds, as the clear
// colour of the Vulkan image the live compute backend creates for it.
//
// A DCC plane that holds one clear code everywhere IS the image: every texel has the same value and
// the base bytes are not texels. The value comes from the code, or, for code 0x10, from the first
// texel of each 256-byte block of the base (gfx10_dcc_clear_from_base).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <optional>
#include <unordered_set>

#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/compute/sampled_dcc_fast_clear.hpp"
#include "shared/live/live_compute.hpp"

namespace prosper::frontend {

using ClearColor = std::array<float, 4>;

// The same conversions the backend's ordinary guest-backed upload makes for these formats: RG8 and
// one and two FP16 channels keep their values, R8 keeps its one channel, RGBA16F is sampled as RGBA8.
inline ClearColor clear_color_of_texel(const prosper::gpu::ShaderResource& r,
                                       const uint8_t* texel) {
    const uint32_t components = r.num_components ? r.num_components : 1u;
    ClearColor out{};
    if (r.format == prosper::gpu::DataFormat::Unorm8) {
        for (uint32_t c = 0; c < 4; ++c)
            out[c] = static_cast<float>(texel[components == 1u ? 0u : c]) / 255.0f;
        return out;
    }
    for (uint32_t c = 0; c < components; ++c) {
        uint16_t half = 0;
        std::memcpy(&half, texel + c * sizeof(half), sizeof(half));
        out[c] = components == 4u ? static_cast<float>(sampled_float16_to_unorm8(half)) / 255.0f
                                  : prosper::gpu::half_to_float(half);
    }
    return out;
}

// The renderer never updates guest metadata, so a clear can be older than a target it drew at this
// address with another extent. Which one is current is not known here: say so, once per image.
inline void announce_clear_over_live_target(const prosper::gpu::ShaderResource& r,
                                            uint64_t program) {
    static std::mutex mutex;
    static std::unordered_set<uint64_t> announced;
    const std::lock_guard<std::mutex> lock(mutex);
    if (announced.size() >= 256 || !announced.insert(r.gpu_addr).second) return;
    std::fprintf(
        stderr,
        "[compute] cleared image 0x%llx %ux%u meta=0x%llx program=0x%llx: the renderer also "
        "holds a target of another extent here; the clear is used and may be older\n",
        (unsigned long long)r.gpu_addr, r.width, r.height, (unsigned long long)r.metadata_addr,
        (unsigned long long)program);
}

// `read_base` returns the image's readable guest bytes, or null. It is called only when the clear
// value lives there, so an ordinary clear never touches the base allocation.
template <typename ReadBase>
std::optional<ClearColor>
sampled_clear_color(const prosper::gpu::ShaderResource& r, bool ordinary_guest_backed_sampled_view,
                    bool arrayed_sampled_view, bool disabled, const uint8_t* metadata,
                    size_t metadata_bytes, size_t base_bytes, ReadBase&& read_base) {
    using prosper::gpu::DataFormat;
    std::array<uint8_t, 4> rgba{};
    if (compute_sampled_dcc_fast_clear_rgba8(r, ordinary_guest_backed_sampled_view,
                                             arrayed_sampled_view, disabled, rgba.data(), 1,
                                             metadata, metadata_bytes, nullptr)) {
        ClearColor out;
        std::ranges::transform(rgba, out.begin(),
                               [](uint8_t v) { return static_cast<float>(v) / 255.0f; });
        return out;
    }
    const uint32_t components = r.num_components ? r.num_components : 1u;
    if (disabled || !ordinary_guest_backed_sampled_view || arrayed_sampled_view || !metadata ||
        components == 3u || !compute_sampled_dcc_clear_shape(r) ||
        metadata_bytes != prosper::gpu::gpu_capture_dcc_metadata_footprint(r))
        return std::nullopt;
    const uint8_t code = metadata[0];
    if ((code != 0x00 && code != 0xc0 && code != prosper::gpu::kGfx10DccClearFromBase) ||
        !std::all_of(metadata, metadata + metadata_bytes, [=](uint8_t c) { return c == code; }))
        return std::nullopt;
    // The rule the graphics path applies to narrow surfaces (gfx10_dcc_fast_clear_admits): never a
    // plane known to be HTILE. Both formats admitted here are never depth views.
    if (prosper::gpu::classify_compression_metadata_kind(prosper::gpu::MetadataKindRequest{
            r.metadata_addr, r.gpu_addr, r.format, r.num_components, r.img_dim}) ==
        prosper::gpu::CompressionMetadataKind::Htile)
        return std::nullopt;
    const uint32_t texel_bytes = prosper::gpu::data_format_bytes(r.format) * components;
    std::array<uint8_t, 8> texel{};
    if (code == prosper::gpu::kGfx10DccClearFromBase) {
        if (!prosper::gpu::gfx10_dcc_clear_from_base(texel.data(), texel_bytes, metadata,
                                                     metadata_bytes, read_base(), base_bytes))
            return std::nullopt;
    } else if (code == 0xc0) {   // every channel 1.0
        if (r.format == DataFormat::Unorm8) {
            texel.fill(0xff);
        } else {
            for (size_t i = 1; i < texel.size(); i += 2) texel[i] = 0x3c;
        }
    }
    return clear_color_of_texel(r, texel.data());
}

}   // namespace prosper::frontend
