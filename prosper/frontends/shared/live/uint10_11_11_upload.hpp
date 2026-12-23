// Widens 10_11_11_UINT words for a sampled image. Vulkan has no such format, so the image is
// R16G16B16A16_UINT: every field fits, and the absent alpha reads integer 1.
#pragma once
#include "shared/live/live_compute_storage_codec.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace prosper::frontend {

// `words` holds four bytes per texel, `rgba16` receives eight. They must not overlap.
inline void widen_uint10_11_11(const uint8_t* words, size_t texels, uint8_t* rgba16) {
    parallel_compute_texels(texels, texels * 12u, [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t) {
            uint32_t channels[4];
            unpack_uint10_11_11(words + t * 4u, channels);
            for (size_t c = 0; c < 4; ++c) {
                const auto channel = static_cast<uint16_t>(channels[c]);
                std::memcpy(rgba16 + t * 8u + c * 2u, &channel, sizeof(channel));
            }
        }
    });
}

}   // namespace prosper::frontend
