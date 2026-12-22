#include "shared/live/submit_renderer/synthetic_texture.hpp"

#include "diagnostics/env_cache.hpp"
#include "gpu/texture/bc_decode.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace prosper::frontend::submit_renderer {

void apply_synthetic_texture(std::vector<uint8_t>& pixels, VkFormat format,
                             const prosper::gpu::ShaderResource& resource, uint32_t width,
                             uint32_t height, uint64_t draw_index) {
    // NOLINTBEGIN(concurrency-mt-unsafe): read once per call site (env_cache.hpp)
    const char* test_texture = PROSPER_ENV_VALUE("PROSPER_TESTTEX");
    const char* test_texture_binding = PROSPER_ENV_VALUE("PROSPER_TESTTEX_BINDING");
    const char* test_texture_draw = PROSPER_ENV_VALUE("PROSPER_TESTTEX_DRAW");
    // NOLINTEND(concurrency-mt-unsafe)
    const bool test_this_texture =
        test_texture &&
        (!test_texture_binding || strtoul(test_texture_binding, nullptr, 0) == resource.binding) &&
        (!test_texture_draw || strtoull(test_texture_draw, nullptr, 0) == draw_index);
    if (test_this_texture) {
        const uint32_t slices = resource.img_dim == 2u ? std::max(resource.depth, 1u) : 1u;
        if (!strcmp(test_texture, "zero")) {
            std::fill(pixels.begin(), pixels.end(), 0);
        } else if (format == VK_FORMAT_R16G16B16A16_SFLOAT) {
            for (uint32_t z = 0; z < slices; ++z)
                for (uint32_t y = 0; y < height; ++y)
                    for (uint32_t x = 0; x < width; ++x) {
                        uint16_t* p = reinterpret_cast<uint16_t*>(
                            pixels.data() + (((size_t)z * height + y) * width + x) * 8);
                        const bool ck = ((x / 64) ^ (y / 64) ^ z) & 1;
                        p[0] = prosper::gpu::float_to_half((float)x / width);
                        p[1] = prosper::gpu::float_to_half((float)y / height);
                        p[2] = prosper::gpu::float_to_half(ck ? 0.8f : 0.16f);
                        p[3] = prosper::gpu::float_to_half(1.0f);
                    }
        } else if (format == VK_FORMAT_R8_UNORM) {
            for (uint32_t z = 0; z < slices; ++z)
                for (uint32_t y = 0; y < height; ++y)
                    for (uint32_t x = 0; x < width; ++x) {
                        const bool ck = ((x / 64) ^ (y / 64) ^ z) & 1;
                        pixels[((size_t)z * height + y) * width + x] = ck ? 200 : 40;
                    }
        } else if (format == VK_FORMAT_R8G8_UNORM) {
            for (uint32_t z = 0; z < slices; ++z)
                for (uint32_t y = 0; y < height; ++y)
                    for (uint32_t x = 0; x < width; ++x) {
                        const bool ck = ((x / 64) ^ (y / 64) ^ z) & 1;
                        uint8_t* p = &pixels[(((size_t)z * height + y) * width + x) * 2];
                        p[0] = ck ? 200 : 40;
                        p[1] = ck ? 40 : 200;
                    }
        } else if (format == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            for (uint32_t z = 0; z < slices; ++z)
                for (uint32_t y = 0; y < height; ++y)
                    for (uint32_t x = 0; x < width; ++x) {
                        const bool ck = ((x / 64) ^ (y / 64) ^ z) & 1;
                        const float values[3] = {
                            static_cast<float>(x) / width,
                            static_cast<float>(y) / height,
                            ck ? 8.0f : 0.16f,
                        };
                        const uint32_t packed =
                            static_cast<uint32_t>(prosper::gpu::float_to_f11(values[0])) |
                            (static_cast<uint32_t>(prosper::gpu::float_to_f11(values[1])) << 11) |
                            (static_cast<uint32_t>(prosper::gpu::float_to_f10(values[2])) << 22);
                        std::memcpy(pixels.data() + (((size_t)z * height + y) * width + x) * 4,
                                    &packed, sizeof(packed));
                    }
        } else {
            for (uint32_t z = 0; z < slices; ++z)
                for (uint32_t y = 0; y < height; ++y)
                    for (uint32_t x = 0; x < width; ++x) {
                        uint8_t* p = &pixels[(((size_t)z * height + y) * width + x) * 4];
                        bool ck = ((x / 64) ^ (y / 64) ^ z) & 1;
                        p[0] = (uint8_t)(255 * x / width);
                        p[1] = (uint8_t)(255 * y / height);
                        p[2] = ck ? 200 : 40;
                        p[3] = 255;
                    }
        }
    }
}

} // namespace prosper::frontend::submit_renderer
