// The storage images that a draw's 2D upload and write-back can carry once they are seen as what
// their memory is.
#pragma once

#include "gpu/resources/shader_resources.hpp"

namespace prosper::frontend::submit_renderer {

// Fills `plain` and returns true for
// - a 2D array of one layer: Unity's XR macros make every full-screen UAV one. Its texels lie where
//   a plain 2D image has them, and only the view is an array's.
// - R11G11B10 that the shader packs into words by itself (it declares R32ui): the words.
inline bool plain_storage_image(const prosper::gpu::ShaderResource& r,
                                const prosper::gpu::SpirvDescriptorBinding& declared,
                                prosper::gpu::ShaderResource& plain) {
    using namespace prosper::gpu;
    if (r.cls != ResourceClass::StorageImage || declared.image_dim != 1u ||
        declared.image_multisampled)
        return false;
    const bool one_layer = r.img_dim == 5u && r.depth <= 1u && declared.image_arrayed;
    const bool packed = r.format == DataFormat::Float10_11_11 &&
                        declared.image_numeric_class == SpirvImageNumericClass::Uint &&
                        declared.storage_image_format == kSpirvImageFormatR32ui;
    if (!one_layer && !packed) return false;
    plain = r;
    if (one_layer) plain.img_dim = 1u;
    if (packed) {
        plain.format = DataFormat::Uint32;
        plain.num_components = 1u;
    }
    return true;
}

}   // namespace prosper::frontend::submit_renderer
