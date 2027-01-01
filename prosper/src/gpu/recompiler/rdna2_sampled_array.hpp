// Sampled array declarations must match the view owned by each backend. The graphics uploader
// and compute's reflection-selected views deliberately have different contracts.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/bc_decode.hpp"

namespace prosper::gpu {
struct SampledArrayContract {
    bool resource_arrayed = false;
    bool graphics_declared_array = false;   // the renderer makes the view that the shader declares
    bool declared_arrayed = false;
    bool gather_has_layer = false;   // the address names a layer and the view has layers
    bool float_array_gather = false;   // admitted with full-width operands and no controls
};

inline SampledArrayContract sampled_array_contract(const Rdna2Inst& in,
                                                   const ShaderResource& resource, bool compute) {
    SampledArrayContract result;
    // BC graphics arrays follow the uploaded resource shape, even for a layer-zero 2D read.
    // A graphics DIM=2D read of any other format instead selects the renderer's base slice.
    result.resource_arrayed =
        guest_texture_is_uploaded_array(resource.img_dim, resource.depth, resource.format);
    result.graphics_declared_array = !compute && result.resource_arrayed &&
                                     guest_array_follows_declaration(resource.format) &&
                                     resource.cls == ResourceClass::Texture;
    result.declared_arrayed =
        result.resource_arrayed && !(result.graphics_declared_array && in.mimg_dim == 1u);
    const uint32_t form = rdna2_mimg_gather_form(in.opcode);
    const bool gather = form == 0x47u || form == 0x40u || form == 0x57u;
    const bool compare_gather = form == 0x4fu || form == 0x5fu;
    // CONFIDENCE: HIGH — DIM5 gather consumes [u,v,layer] (after an optional spatial offset).
    // The retained compute invocation supplies a dynamic float layer on a Float16 T#. Compute
    // owns full reflection-selected array views, including one-layer arrays; graphics upload
    // eligibility cannot remove that operand. Query the same selected view's layer count.
    const bool compute_float_array =
        compute && in.mimg_dim == 5u && resource.img_dim == 5u && resource.depth != 0u &&
        resource.cls == ResourceClass::Texture &&
        (resource.num_components == 1u || resource.num_components == 2u ||
         resource.num_components == 4u) &&
        (resource.format == DataFormat::Float16 || resource.format == DataFormat::Float32);
    result.declared_arrayed |= compute_float_array && (gather || in.opcode == 0x0eu);
    result.float_array_gather =
        in.mimg_dim == 5u && gather &&
        ((result.graphics_declared_array && resource.format == DataFormat::Float32) ||
         compute_float_array);
    // As image_sample_c_lz, whose bindings these share: a compute program's array is always one.
    result.declared_arrayed |= compute && compare_gather && in.mimg_dim == 5u;
    // An explicit level reads the layer that image_sample_l would, through the same view.
    const bool level_gather = compute && in.opcode == kMimgOpcodeGather4L;
    result.declared_arrayed |= level_gather && in.mimg_dim == 5u && resource.img_dim == 5u;
    result.gather_has_layer =
        in.mimg_dim == 5u && (gather || compare_gather || level_gather) && result.declared_arrayed;
    return result;
}
} // namespace prosper::gpu
