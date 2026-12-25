// unorm10_to_rgba8.hpp -- the eight-bit picture of a 10:10:10:2 UNORM image (red in bits [9:0], alpha in
// bits [31:30]). The renderer keeps such a target as it is; a screenshot, an inspection image and the CPU
// present path want RGBA8. The tables are exact by construction: they are filled from the rounding
// expression itself.
#pragma once
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace prosper::frontend {

// One 10-bit channel to 8 bits, rounded to nearest. This is the original per-channel expression;
// the tables below are computed from it, so there is exactly one definition of the rounding.
constexpr uint8_t unorm10_channel_to_8(uint32_t v) {
    return static_cast<uint8_t>((v * 255U + 511U) / 1023U);
}
// The 2-bit alpha to 8 bits (0, 85, 170, 255).
constexpr uint8_t unorm2_alpha_to_8(uint32_t a) {
    return static_cast<uint8_t>((a * 255U + 1U) / 3U);
}

namespace detail {
constexpr std::array<uint8_t, 1024> make_unorm10_table() {
    std::array<uint8_t, 1024> table{};
    for (uint32_t v = 0; v < 1024; ++v) table[v] = unorm10_channel_to_8(v);
    return table;
}
constexpr std::array<uint8_t, 4> make_unorm2_table() {
    std::array<uint8_t, 4> table{};
    for (uint32_t a = 0; a < 4; ++a) table[a] = unorm2_alpha_to_8(a);
    return table;
}
}   // namespace detail

inline constexpr std::array<uint8_t, 1024> kUnorm10To8 = detail::make_unorm10_table();
inline constexpr std::array<uint8_t, 4> kUnorm2To8 = detail::make_unorm2_table();

// The one validation both entry points share: a non-empty, non-overflowing extent whose packed size is
// exactly width*height words. Returns false (and leaves `texels` alone) otherwise.
inline bool unorm10_texel_count(const uint8_t* packed, size_t packed_bytes, uint64_t width,
                                uint64_t height, size_t& texels) {
    if (!packed || !width || !height || width > SIZE_MAX / height) return false;
    const size_t count = static_cast<size_t>(width * height);
    if (count > SIZE_MAX / 4 || packed_bytes != count * 4) return false;
    texels = count;
    return true;
}

// Unpack `texels` packed words into `texels * 4` RGBA8 bytes. Neither buffer is checked; the caller
// owns both sizes. `out` is fully overwritten (every byte), so it need not be zeroed first.
inline void unpack_unorm10_words_to_rgba8(const uint8_t* packed, size_t texels, uint8_t* out) {
    for (size_t t = 0; t < texels; ++t) {
        uint32_t word;
        std::memcpy(&word, packed + t * 4, sizeof(word));
        const uint32_t r = kUnorm10To8[word & 0x3ffU];
        const uint32_t g = kUnorm10To8[(word >> 10) & 0x3ffU];
        const uint32_t b = kUnorm10To8[(word >> 20) & 0x3ffU];
        const uint32_t a = kUnorm2To8[word >> 30];
        if constexpr (std::endian::native == std::endian::little) {
            const uint32_t rgba = r | (g << 8) | (b << 16) | (a << 24);
            std::memcpy(out + t * 4, &rgba, sizeof(rgba));
        } else {
            out[t * 4 + 0] = static_cast<uint8_t>(r);
            out[t * 4 + 1] = static_cast<uint8_t>(g);
            out[t * 4 + 2] = static_cast<uint8_t>(b);
            out[t * 4 + 3] = static_cast<uint8_t>(a);
        }
    }
}

// Returns false when `bytes` is not exactly width*height packed words.
inline bool unpack_unorm10_to_rgba8(const uint8_t* packed, size_t packed_bytes, uint64_t width,
                                    uint64_t height, std::vector<uint8_t>& rgba8) {
    size_t texels = 0;
    if (!unorm10_texel_count(packed, packed_bytes, width, height, texels)) return false;
    rgba8.resize(texels * 4);
    unpack_unorm10_words_to_rgba8(packed, texels, rgba8.data());
    return true;
}

// The RGBA8 pixels of a packed picture. The last conversion is kept, so that asking for the same pixels
// again gives the same allocation: a present path compares those to find which submit made its frame.
// Renderer thread only.
inline std::shared_ptr<const std::vector<uint8_t>>
unorm10_picture_rgba8(const std::shared_ptr<const std::vector<uint8_t>>& packed) {
    static std::weak_ptr<const std::vector<uint8_t>> source;
    static std::shared_ptr<const std::vector<uint8_t>> converted;
    if (!packed || packed->empty()) return packed;
    if (converted && source.lock() == packed) return converted;
    auto rgba8 = std::make_shared<std::vector<uint8_t>>(packed->size() / 4 * 4);
    unpack_unorm10_words_to_rgba8(packed->data(), packed->size() / 4, rgba8->data());
    source = packed;
    converted = std::move(rgba8);
    return converted;
}

}   // namespace prosper::frontend
