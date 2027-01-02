#include "gpu/recompiler/images_beside_atomics.hpp"

#include <algorithm>

namespace prosper::gpu {
namespace {

bool same_texels(const ShaderResource& a, const ShaderResource& b) {
    return a.gpu_addr == b.gpu_addr && a.size == b.size && a.width == b.width &&
           a.height == b.height && a.depth == b.depth && a.img_dim == b.img_dim &&
           a.tile_mode == b.tile_mode && a.linear_row_pitch_bytes == b.linear_row_pitch_bytes &&
           a.layer_stride_bytes == b.layer_stride_bytes && a.num_components == b.num_components &&
           a.in_mip_tail == b.in_mip_tail && a.mip_tail_offset == b.mip_tail_offset &&
           a.mip_tail_x == b.mip_tail_x && a.mip_tail_y == b.mip_tail_y &&
           a.compression_enabled == b.compression_enabled && a.metadata_addr == b.metadata_addr;
}

}   // namespace

std::vector<uint32_t> image_atomic_pcs(std::span<const Rdna2Inst> ins) {
    std::vector<uint32_t> pcs;
    for (const Rdna2Inst& in : ins)
        if (in.fmt == Rdna2Format::MIMG && rdna2_mimg_opcode_is_atomic(in.opcode))
            pcs.push_back(in.pc);
    return pcs;
}

std::set<uint32_t> images_beside_atomics(std::span<const uint32_t> atomic_pcs,
                                         const ShaderResourceTable& table) {
    std::set<uint32_t> bindings;
    const auto eligible = [](const ShaderResource& image) {
        return shader_resource_supports_atomic_image_buffer(image) &&
               shader_resource_atomic_texel_bytes(image) == 4u;
    };
    for (const uint32_t pc : atomic_pcs) {
        const ShaderResource* counted =
            table.image_by_fetch_pc(pc, ImageResourceRequirement::StorageOnly);
        if (!counted || !eligible(*counted)) continue;
        for (const ShaderResource& image : table.resources)
            if (eligible(image) && same_texels(image, *counted)) bindings.insert(image.binding);
    }
    return bindings;
}

}   // namespace prosper::gpu
