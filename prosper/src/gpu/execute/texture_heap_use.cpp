#include "gpu/execute/texture_heap_use.hpp"
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/resources/texture_heap.hpp"

#include <algorithm>

namespace prosper::gpu {
namespace {
bool has_heap(const ShaderResourceTable& table, uint32_t pc) {
    return std::ranges::any_of(table.resources, [pc](const ShaderResource& resource) {
        return resource.heap_records && resource.fetch_pc == pc;
    });
}
}   // namespace

void add_texture_heaps(ShaderResourceTable& table, std::span<const SrtUse> uses) {
    if (!texture_heaps_served()) return;
    for (const SrtUse& use : uses) {
        if (use.kind != kTextureHeapUse || has_heap(table, use.use_pc)) continue;
        const auto shape = texture_heap_shape(use.mimg_dim);
        // A comparison needs a depth view, which an element of any format is not.
        if (!shape || use.is_depth_compare || use.is_storage_image) continue;
        // A table that holds no texture needs no region: entry 0 is the image of zeros.
        const uint32_t region = texture_heap_region({.first = use.table_base,
                                                     .stride = use.table_entry_stride,
                                                     .records = use.table_record_count,
                                                     .shape = *shape});
        if (!region && use.table_record_count) continue;
        ShaderResource stand_in;
        stand_in.cls = ResourceClass::Texture;
        stand_in.format = DataFormat::Unorm8;   // any that samples as floats
        stand_in.num_components = 4;
        stand_in.gpu_addr = use.table_base;
        stand_in.size = 4;
        stand_in.width = stand_in.height = 1;
        // What the image routes need to read a real cube image or a real array, not a stack of layers.
        stand_in.depth = *shape == TextureHeapShape::Cube     ? 6
                         : *shape == TextureHeapShape::Planes ? 2
                                                              : 1;
        stand_in.img_dim = use.mimg_dim;
        stand_in.fetch_pc = use.use_pc;
        stand_in.heap_region = region;
        stand_in.heap_records = std::max(use.table_record_count, 1u);
        stand_in.heap_stride = use.table_entry_stride;
        if (use.has_samp) apply_sampler_descriptor(stand_in, use.s4.data());
        table.resources.push_back(std::move(stand_in));
    }
}

bool texture_heap_serves(const ShaderResourceTable& table, const SrtUse& use) {
    if (use.kind == kTextureHeapUse) return true;
    return use.kind == 0 && use.use_pc != UINT32_MAX && use.use_pc >> 31 &&
           has_heap(table, use.use_pc & 0xfffffu);
}
}   // namespace prosper::gpu
