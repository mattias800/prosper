// The texels of the vertical image stack that stands for a renderer-owned Z16 depth cube:
// R16G16_UNORM, the depth in the low half and zero in the high half, so that a sample is
// (depth, 0, 0, 1) like that of the console's one-channel surface.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace prosper::frontend {

// clamp(depth, 0, 1) * 65535, rounded to nearest; NaN is 0. The same integer steps as
// build_compute_depth_to_unorm16, so both routes give the same texels on every device.
inline uint32_t depth_bits_to_unorm16(uint32_t bits) {
    if (bits >= 0x80000000u || bits > 0x7f800000u) return 0u;   // negative or NaN
    if (bits >= 0x3f800000u) return 0xffffu;
    const uint32_t exponent = bits >> 23;
    if (exponent < 94u) return 0u;   // below 2^-32
    // depth * 2^32
    const uint32_t mantissa = (bits & 0x7fffffu) | 0x800000u;
    const uint32_t scaled =
        exponent >= 118u ? mantissa << (exponent - 118u) : mantissa >> (118u - exponent);
    return (scaled - (scaled >> 16u) + 0x8000u) >> 16u;
}

// `source` holds the floats of a D32 readback.
inline void depth_to_cube_texels(uint8_t* dst, const uint8_t* source, size_t pixels) {
    for (size_t i = 0; i < pixels; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, source + i * 4u, sizeof(bits));
        const uint32_t texel = depth_bits_to_unorm16(bits);
        std::memcpy(dst + i * 4u, &texel, sizeof(texel));
    }
}

// `source` holds the game's own 16-bit texels.
inline void unorm16_to_cube_texels(uint8_t* dst, const uint8_t* source, size_t pixels) {
    for (size_t i = 0; i < pixels; ++i) {
        uint16_t value = 0;
        std::memcpy(&value, source + i * 2u, sizeof(value));
        const uint32_t texel = value;
        std::memcpy(dst + i * 4u, &texel, sizeof(texel));
    }
}

} // namespace prosper::frontend
