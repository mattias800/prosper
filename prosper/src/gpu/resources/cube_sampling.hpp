// cube_sampling.hpp -- which cube textures a draw or a dispatch samples through a real cube image.
//
// The recompiler and the renderer both have to know. The recompiler decides here, from the descriptor
// alone, and the renderer and the compute backend follow what the module declares.
#pragma once

#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/bc_decode.hpp"

namespace prosper::gpu {

// The others are sampled as six faces stacked in one 2D image, at level zero: cubes that are compared
// with a reference, and the formats of depth cubes, whose faces the renderer keeps as depth images.
inline bool draw_samples_cube_image(const ShaderResource& r) {
    if (r.cls != ResourceClass::Texture || r.img_dim != 3u || r.depth < 6u ||
        r.sample_count != 1u || r.depth_compare || !r.width || r.width != r.height)
        return false;
    switch (r.format) {
        case DataFormat::Float16:
            return r.num_components == 1u || r.num_components == 2u || r.num_components == 4u;
        case DataFormat::Unorm8:
            return r.num_components == 1u || r.num_components == 2u || r.num_components == 4u;
        case DataFormat::Float10_11_11: return r.num_components == 3u;
        case DataFormat::Unorm2_10_10_10: return r.num_components == 4u;
        default: return bc_block_bytes(r.format) != 0u;
    }
}

// The faces a cube texture has in memory: six, or six of every cube of an array.
inline uint32_t cube_faces(const ShaderResource& r) {
    return r.depth > 6u ? r.depth / 6u * 6u : 6u;
}

// Whether the compression metadata of an array is known to lie face after face, each as long as that of
// one level. CONFIDENCE: LOW where there are more levels: their metadata lies between the faces.
inline bool cube_metadata_is_by_face(const ShaderResource& r) {
    return r.declared_mip_levels <= 1u && !r.mip_chain_max_level && !r.in_mip_tail;
}

// Such a cube is an array of cubes, and the shader says which one it wants.
inline bool draw_samples_cube_array(const ShaderResource& r) {
    return draw_samples_cube_image(r) && cube_faces(r) > 6u;
}

}   // namespace prosper::gpu
