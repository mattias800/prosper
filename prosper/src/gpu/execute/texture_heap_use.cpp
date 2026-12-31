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
        if (!shape || use.is_storage_image) continue;
        // The comparison with a cube's face reads a stack of layers, which no heap has.
        if (use.is_depth_compare && *shape == TextureHeapShape::Cube) continue;
        const uint32_t region = texture_heap_region({.first = use.table_base,
                                                     .stride = use.table_entry_stride,
                                                     .records = use.table_record_count,
                                                     .shape = *shape});
        if (!region) continue;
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
        // The program compares what it reads by itself, so an element needs no depth view.
        stand_in.depth_compare = use.is_depth_compare;
        stand_in.fetch_pc = use.use_pc;
        stand_in.heap_region = region;
        stand_in.heap_records = use.table_record_count;
        stand_in.heap_stride = use.table_entry_stride;
        if (use.has_samp) apply_sampler_descriptor(stand_in, use.s4.data());
        table.resources.push_back(std::move(stand_in));
    }
}

bool texture_heap_serves(const ShaderResourceTable& table, const SrtUse& use) {
    if (use.kind == kTextureHeapUse) return true;
    if (use.heap_answers) return has_heap(table, use.use_pc);
    return use.kind == 0 && use.use_pc != UINT32_MAX && use.use_pc >> 31 &&
           has_heap(table, use.use_pc & 0xfffffu);
}
}   // namespace prosper::gpu
