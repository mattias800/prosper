// live_compute_storage_codec.cpp -- whole ranges and images of guest texels to and from the words that
// compute shaders work on. The per-texel pieces are in the header.
#include "shared/live/live_compute_storage_codec.hpp"

#include "gpu/texture/tile.hpp"
#include "shared/compute/linear_image_pitch.hpp"
#include "shared/live/live_compute.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace prosper::frontend {

uint8_t storage_pack_unorm8(uint32_t float_bits) {
    float value;
    std::memcpy(&value, &float_bits, sizeof(value));
    if (!(value > 0.0f)) return 0;   // Includes negative values and NaN.
    if (value >= 1.0f) return 255;
    const float scaled = value * 255.0f;
    const uint32_t whole = static_cast<uint32_t>(scaled);
    return static_cast<uint8_t>(whole + (scaled - static_cast<float>(whole) >= 0.5f));
}

uint16_t storage_pack_unorm16(uint32_t float_bits) {
    float value;
    std::memcpy(&value, &float_bits, sizeof(value));
    if (!(value > 0.0f)) return 0;   // Includes negative values and NaN.
    if (value >= 1.0f) return 65535;
    // Round half up. In double the product is exact; a float product rounds first, and k + 0.4985
    // became k + 1.
    const auto halves = static_cast<uint32_t>(static_cast<double>(value) * (2.0 * 65535.0));
    return static_cast<uint16_t>((halves + 1u) / 2u);
}

uint32_t storage_unpack_float16_bits(uint16_t half_bits) {
    // Full binary16 lookup: the source domain is only 64 Ki entries, while Astro Bot expands more
    // than 33 million FP16 channels for one 4K storage image. Keeping the already-converted float
    // bits in a 256 KiB table removes the branchy scalar decoder from that inner loop without
    // changing a single NaN payload, signed zero, subnormal, or infinity bit.
    static const std::array<uint32_t, 65536> table = [] {
        std::array<uint32_t, 65536> result{};
        for (uint32_t bits = 0; bits < result.size(); ++bits) {
            const float value = prosper::gpu::half_to_float(static_cast<uint16_t>(bits));
            std::memcpy(&result[bits], &value, sizeof(value));
        }
        return result;
    }();
    return table[half_bits];
}

namespace {

const std::array<uint8_t, 65536>& sampled_float16_unorm8_table() {
    static const std::array<uint8_t, 65536> table = [] {
        std::array<uint8_t, 65536> result{};
        for (uint32_t bits = 0; bits < result.size(); ++bits) {
            float value = prosper::gpu::half_to_float(static_cast<uint16_t>(bits));
            if (std::isnan(value)) value = 0.0f;
            value = value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
            result[bits] = static_cast<uint8_t>(std::lround(value * 255.0f));
        }
        return result;
    }();
    return table;
}

}   // namespace

uint8_t sampled_float16_to_unorm8(uint16_t half_bits) {
    // The guest-backed sampled fallback maps NaN/negative to zero and positive infinity to one,
    // matching its historical scalar clamp exactly. Cache every possible input so it avoids
    // half_to_float + lround for every channel. Direct-bound renderer targets bypass this entirely.
    return sampled_float16_unorm8_table()[half_bits];
}

uint32_t storage_image_guest_texel_bytes(prosper::gpu::DataFormat format, uint32_t components) {
    using prosper::gpu::DataFormat;
    if (components < 1u || components > 4u || !storage_unpack_supported(format)) return 0;
    if (const uint32_t packed = prosper::gpu::packed_image_texel_bytes(format)) return packed;
    const uint32_t component_bytes = prosper::gpu::data_format_bytes(format);
    if (!component_bytes || component_bytes > UINT32_MAX / components) return 0;
    return component_bytes * components;
}

bool storage_image_unpack_raw_uvec4(const uint8_t* source, size_t source_bytes,
                                    prosper::gpu::DataFormat format, uint32_t components,
                                    size_t texels, uint32_t* channels, size_t channel_dwords) {
    const uint32_t guest_texel = storage_image_guest_texel_bytes(format, components);
    if (!source || !channels || !guest_texel || texels > SIZE_MAX / guest_texel ||
        texels > SIZE_MAX / 4u || source_bytes < texels * guest_texel ||
        channel_dwords < texels * 4u)
        return false;
    storage_unpack_range(source, guest_texel, format, components, texels, channels);
    return true;
}

size_t storage_image_raw_uvec4_source_bytes(prosper::gpu::DataFormat format, uint32_t components,
                                            uint32_t width, uint32_t height, uint32_t depth,
                                            uint32_t tile_mode, bool in_mip_tail,
                                            uint32_t mip_tail_bytes) {
    const uint32_t guest_texel = storage_image_guest_texel_bytes(format, components);
    if (!guest_texel || !width || !height || !depth) return 0;
    if (prosper::gpu::tile_mode_is_tiled(tile_mode)) {
        if (depth > 1u)
            return prosper::gpu::tiled_volume_bytes(width, height, depth, tile_mode, guest_texel);
        if (in_mip_tail) return mip_tail_bytes;
        return prosper::gpu::tiled_surface_bytes(width, height, tile_mode, 0, guest_texel);
    }
    if (width > SIZE_MAX / height) return 0;
    const size_t plane_texels = static_cast<size_t>(width) * height;
    if (plane_texels > SIZE_MAX / depth) return 0;
    const size_t texels = plane_texels * depth;
    return texels <= SIZE_MAX / guest_texel ? texels * guest_texel : 0;
}

bool storage_image_detile_texels(const uint8_t* source, size_t source_bytes, uint32_t guest_texel,
                                 const StorageImageLayout& at, uint8_t* linear) {
    if (at.depth > 1u)
        return at.in_mip_tail
                   ? prosper::gpu::detile_volume_tail_level(
                         linear, source, source_bytes, at.width, at.height, at.depth, at.tile_mode,
                         guest_texel, at.mip_tail_x, at.mip_tail_y)
                   : prosper::gpu::detile_volume(linear, source, source_bytes, at.width, at.height,
                                                 at.depth, at.tile_mode, guest_texel);
    if (at.in_mip_tail)
        prosper::gpu::detile_surface_level(linear, source, source_bytes, at.width, at.height,
                                           at.tile_mode, guest_texel, at.mip_tail_x, at.mip_tail_y);
    else
        prosper::gpu::detile_surface(linear, source, at.width, at.height, at.tile_mode, 0,
                                     guest_texel);
    return true;
}

bool storage_image_tile_texels(const uint8_t* linear, uint32_t guest_texel,
                               const StorageImageLayout& at, uint8_t* destination,
                               size_t destination_bytes, size_t linear_row_pitch) {
    if (!prosper::gpu::tile_mode_is_tiled(at.tile_mode)) {
        const size_t row = static_cast<size_t>(at.width) * guest_texel;   // #4618: padded rows
        if (linear_row_pitch <= row || at.depth != 1u || at.in_mip_tail)
            std::memcpy(destination, linear, row * at.height * at.depth);
        else if (destination_bytes < linear_row_pitch * (at.height - 1u) + row)
            return false;
        else
            copy_linear_rows(destination, linear_row_pitch, linear, row, row, at.height);
        return true;
    }
    if (at.depth > 1u)
        return at.in_mip_tail
                   ? prosper::gpu::tile_volume_tail_level(
                         destination, destination_bytes, linear, at.width, at.height, at.depth,
                         at.tile_mode, guest_texel, at.mip_tail_x, at.mip_tail_y)
                   : prosper::gpu::tile_volume(destination, destination_bytes, linear, at.width,
                                               at.height, at.depth, at.tile_mode, guest_texel);
    if (at.in_mip_tail)
        prosper::gpu::tile_surface_level(destination, destination_bytes, linear, at.width,
                                         at.height, at.tile_mode, guest_texel, at.mip_tail_x,
                                         at.mip_tail_y);
    else
        prosper::gpu::tile_surface(destination, linear, at.width, at.height, at.tile_mode, 0,
                                   guest_texel);
    return true;
}

bool storage_image_materialize_raw_uvec4(const uint8_t* source, size_t source_bytes,
                                         prosper::gpu::DataFormat format, uint32_t components,
                                         uint32_t width, uint32_t height, uint32_t depth,
                                         uint32_t tile_mode, bool in_mip_tail,
                                         uint32_t mip_tail_bytes, uint32_t mip_tail_x,
                                         uint32_t mip_tail_y, uint32_t* channels,
                                         size_t channel_dwords) {
    const uint32_t guest_texel = storage_image_guest_texel_bytes(format, components);
    const size_t required_source = storage_image_raw_uvec4_source_bytes(
        format, components, width, height, depth, tile_mode, in_mip_tail, mip_tail_bytes);
    if (!source || !channels || !guest_texel || !required_source ||
        source_bytes < required_source || width > SIZE_MAX / height)
        return false;
    const size_t plane_texels = static_cast<size_t>(width) * height;
    if (plane_texels > SIZE_MAX / depth) return false;
    const size_t texels = plane_texels * depth;
    if (texels > SIZE_MAX / guest_texel) return false;
    const size_t linear_bytes = texels * guest_texel;

    if (!prosper::gpu::tile_mode_is_tiled(tile_mode))
        return storage_image_unpack_raw_uvec4(source, source_bytes, format, components, texels,
                                              channels, channel_dwords);

    std::vector<uint8_t> linear(linear_bytes);
    const bool detiled = storage_image_detile_texels(
        source, source_bytes, guest_texel,
        {width, height, depth, tile_mode, in_mip_tail, mip_tail_x, mip_tail_y}, linear.data());
    return detiled && storage_image_unpack_raw_uvec4(linear.data(), linear.size(), format,
                                                     components, texels, channels, channel_dwords);
}

bool storage_image_writeback_raw_uvec4(const uint32_t* channels, size_t channel_dwords,
                                       prosper::gpu::DataFormat format, uint32_t components,
                                       uint32_t width, uint32_t height, uint32_t depth,
                                       uint32_t tile_mode, bool in_mip_tail,
                                       uint32_t mip_tail_bytes, uint32_t mip_tail_x,
                                       uint32_t mip_tail_y, uint8_t* destination,
                                       size_t destination_bytes, size_t linear_row_pitch) {
    const uint32_t guest_texel = storage_image_guest_texel_bytes(format, components);
    const size_t required_destination = storage_image_raw_uvec4_source_bytes(
        format, components, width, height, depth, tile_mode, in_mip_tail, mip_tail_bytes);
    if (!channels || !destination || !guest_texel || !storage_pack_supported(format) ||
        !required_destination || destination_bytes < required_destination ||
        width > SIZE_MAX / height)
        return false;
    const size_t plane_texels = static_cast<size_t>(width) * height;
    if (plane_texels > SIZE_MAX / depth) return false;
    const size_t texels = plane_texels * depth;
    if (texels > SIZE_MAX / 4u || channel_dwords < texels * 4u || texels > SIZE_MAX / guest_texel)
        return false;

    std::vector<uint8_t> linear(texels * guest_texel);
    storage_pack_range(channels, format, components, texels, linear.data(), guest_texel);
    return storage_image_tile_texels(
        linear.data(), guest_texel,
        {width, height, depth, tile_mode, in_mip_tail, mip_tail_x, mip_tail_y}, destination,
        destination_bytes, linear_row_pitch);
}

void storage_pack_unorm8_range(const uint32_t* channels, uint32_t components, size_t texels,
                               uint8_t* packed) {
    if (!channels || !packed || !texels || !components || components > 4) return;
#if defined(PROSPER_HAVE_TARGET_F16C)
    static const bool use_avx2 =
        // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing in the process sets it
        std::getenv("PROSPER_NO_AVX2_UNORM8_PACK") == nullptr && __builtin_cpu_supports("avx2");
#endif
    parallel_compute_texels(
        texels, texels * (sizeof(uint32_t) * 4u + components), [&](size_t begin, size_t end) {
#if defined(PROSPER_HAVE_TARGET_F16C)
            if (use_avx2) {
                storage_pack_unorm8_avx2(channels, components, begin, end, packed);
                return;
            }
#endif
            for (size_t texel = begin; texel < end; ++texel)
                for (uint32_t channel = 0; channel < components; ++channel)
                    packed[texel * components + channel] =
                        storage_pack_unorm8(channels[texel * 4 + channel]);
        });
}

void storage_unpack_float16x4_range(const uint8_t* rgba16f, size_t texels, uint32_t* channels) {
    if (!rgba16f || !channels || !texels) return;
#if defined(PROSPER_HAVE_TARGET_F16C)
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing in the process sets it
    static const bool use_f16c = std::getenv("PROSPER_NO_F16C_STORAGE_UNPACK") == nullptr &&
                                 __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
#endif
    parallel_compute_texels(
        texels, texels * (sizeof(uint16_t) * 4u + sizeof(uint32_t) * 4u),
        [&](size_t begin, size_t end) {
#if defined(PROSPER_HAVE_TARGET_F16C)
            if (use_f16c) {
                storage_unpack_float16x4_f16c(rgba16f, begin, end, channels);
                return;
            }
#endif
            for (size_t texel = begin; texel < end; ++texel)
                for (uint32_t channel = 0; channel < 4; ++channel) {
                    uint16_t bits = 0;
                    std::memcpy(&bits, rgba16f + texel * 8 + channel * sizeof(bits), sizeof(bits));
                    channels[texel * 4 + channel] = storage_unpack_float16_bits(bits);
                }
        });
}

void storage_pack_float16x4_range(const uint32_t* channels, size_t texels, uint8_t* rgba16f) {
    if (!channels || !rgba16f || !texels) return;
#if defined(PROSPER_HAVE_TARGET_F16C)
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing in the process sets it
    static const bool use_f16c = std::getenv("PROSPER_NO_F16C_STORAGE_PACK") == nullptr &&
                                 __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
#endif
    parallel_compute_texels(
        texels, texels * (sizeof(uint32_t) * 4u + sizeof(uint16_t) * 4u),
        [&](size_t begin, size_t end) {
#if defined(PROSPER_HAVE_TARGET_F16C)
            if (use_f16c) {
                storage_pack_float16x4_f16c(channels, begin, end, rgba16f);
                return;
            }
#endif
            for (size_t texel = begin; texel < end; ++texel) {
                for (uint32_t channel = 0; channel < 4; ++channel) {
                    float value;
                    std::memcpy(&value, channels + texel * 4 + channel, sizeof(value));
                    const uint16_t half = prosper::gpu::float_to_half(value);
                    std::memcpy(rgba16f + texel * 8 + channel * sizeof(half), &half, sizeof(half));
                }
            }
        });
}

void pack_float32_to_rgba16f_range(const uint8_t* source, uint32_t components,
                                   size_t source_texel_bytes, size_t texels, uint8_t* rgba16f) {
    if (!source || !rgba16f || !texels || !components || !source_texel_bytes) return;
    const uint32_t carried = std::min(components, 4u);
    const size_t copy_bytes = static_cast<size_t>(carried) * sizeof(float);
    if (copy_bytes > source_texel_bytes) return;   // caller contract; nothing safe to read

    // Four carried channels at the packer's own stride is its input shape already, so hand the
    // surface over whole. The alignment test is not pedantry: `source` is a byte pointer from the
    // decode scratch pool, and the packer indexes it as uint32_t.
    if (carried == 4 && source_texel_bytes == 4 * sizeof(float) &&
        (reinterpret_cast<uintptr_t>(source) % alignof(uint32_t)) == 0) {
        storage_pack_float16x4_range(reinterpret_cast<const uint32_t*>(source), texels, rgba16f);
        return;
    }

    // Fewer carried channels, a padded stride, or an under-aligned source: widen a bounded block to
    // the packer's shape and reuse the same vector path, rather than dropping to a per-value scalar
    // conversion. The block is small enough to stay resident and large enough that the packer's own
    // work-based thread split still sees a worthwhile range.
    constexpr size_t kBlockTexels = 8192;
    static constexpr uint32_t kFloatOneBits = 0x3f800000u;   // 1.0f
    std::vector<uint32_t> block(kBlockTexels * 4);
    for (size_t base = 0; base < texels; base += kBlockTexels) {
        const size_t count = std::min(kBlockTexels, texels - base);
        for (size_t texel = 0; texel < count; ++texel) {
            uint32_t* const widened = block.data() + texel * 4;
            widened[0] = widened[1] = widened[2] = 0u;
            widened[3] = kFloatOneBits;
            std::memcpy(widened, source + (base + texel) * source_texel_bytes, copy_bytes);
        }
        storage_pack_float16x4_range(block.data(), count, rgba16f + base * 8);
    }
}

void sampled_unorm8_to_rgba8_range(const uint8_t* source, uint32_t components, size_t texels,
                                   uint8_t* rgba) {
    if (!source || !rgba || !components || components > 4) return;
    parallel_compute_texels(texels, texels * (components + 4u), [&](size_t begin, size_t end) {
        for (size_t texel = begin; texel < end; ++texel)
            for (uint32_t channel = 0; channel < 4; ++channel)
                rgba[texel * 4 + channel] = channel < components
                                                ? source[texel * components + channel]
                                                : static_cast<uint8_t>(channel == 3 ? 255 : 0);
    });
}

void sampled_float16_to_unorm8_range(const uint8_t* source, uint32_t components, size_t texels,
                                     uint8_t* rgba) {
    if (!source || !rgba || !components || components > 4) return;
    const auto& table = sampled_float16_unorm8_table();
#if defined(PROSPER_HAVE_TARGET_F16C)
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing in the process sets it
    static const bool use_f16c = std::getenv("PROSPER_NO_F16C_SAMPLED") == nullptr &&
                                 __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
#else
    constexpr bool use_f16c = false;
#endif
    parallel_compute_texels(texels, texels * (components * 2u + 4u), [&](size_t begin, size_t end) {
#if defined(PROSPER_HAVE_TARGET_F16C)
        if (components == 4 && use_f16c) {
            sampled_float16x4_to_unorm8_f16c(source, begin, end, rgba, table);
            return;
        }
#endif
        for (size_t texel = begin; texel < end; ++texel) {
            for (uint32_t channel = 0; channel < 4; ++channel) {
                if (channel >= components) {
                    rgba[texel * 4 + channel] = channel == 3 ? 255 : 0;
                    continue;
                }
                uint16_t half = 0;
                std::memcpy(&half, source + (texel * components + channel) * sizeof(half),
                            sizeof(half));
                rgba[texel * 4 + channel] = table[half];
            }
        }
    });
}

}   // namespace prosper::frontend
