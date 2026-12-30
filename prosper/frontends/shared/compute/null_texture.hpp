// The texture that a dispatch reads as zeros where the guest bound none (gpu/execute/null_texture.hpp).
#pragma once
#include "gpu/resources/shader_resources.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace prosper::frontend {
inline bool is_null_texture(const prosper::gpu::ShaderResource& resource) {
    return resource.cls == prosper::gpu::ResourceClass::Texture && !resource.gpu_addr &&
           !resource.size && !resource.host_data && !resource.heap_records;
}

// `null` with one texel (of every face, for a cube) of zeros behind it.
inline prosper::gpu::ShaderResource texture_of_zeros(const prosper::gpu::ShaderResource& null) {
    // Larger than any layout of so small a picture. Nothing writes to a texture.
    alignas(256) static std::array<uint8_t, size_t{64} * 1024> zeros{};
    prosper::gpu::ShaderResource texture = null;
    texture.format = prosper::gpu::DataFormat::Unorm8;
    texture.num_components = 4;
    texture.width = texture.height = 1;
    texture.depth = null.img_dim == 3u ? 6u : 1u;
    texture.size = 4u * texture.depth;
    texture.host_data = zeros.data();
    texture.host_data_size = zeros.size();
    return texture;
}
}   // namespace prosper::frontend
