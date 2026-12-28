// image_linear_index.cpp — flat texel index and bound (image_linear_index.hpp).
#include "gpu/recompiler/ir/ops/image_linear_index.hpp"

#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"

#include <vector>

namespace prosper::gpu::ir {

namespace {
Value guest_index(Builder& ir, std::span<const Value> coordinates, const GuestTexelLayout& g) {
    const Value x = coordinates[0], y = coordinates[1];
    const bool in_blocks = coordinates.size() > 2 && !g.layer_texels;   // z is one of theirs
    const Value low = ir.c32((1u << g.coordinate_bits) - 1u);
    Value packed = ir.or_(ir.and_(x, low), ir.shl(ir.and_(y, low), ir.c32(g.coordinate_bits)));
    if (in_blocks)
        packed =
            ir.or_(packed, ir.shl(ir.and_(coordinates[2], low), ir.c32(2u * g.coordinate_bits)));
    Value offset = ir.c32(0);
    for (uint32_t bit = 0; bit < g.mask_count; ++bit) {
        const Value parity = ir.and_(ir.bit_count(ir.and_(packed, ir.c32(g.mask[bit]))), ir.c32(1));
        offset = ir.or_(offset, ir.shl(parity, ir.c32(bit)));
    }
    Value row = ir.lshr(y, ir.c32(g.block_height_log2));
    if (in_blocks)
        row = ir.iadd(
            row, ir.imul(ir.lshr(coordinates[2], ir.c32(g.block_depth_log2)), ir.c32(g.blocks_y)));
    const Value block =
        ir.iadd(ir.lshr(x, ir.c32(g.block_width_log2)), ir.imul(row, ir.c32(g.blocks_x)));
    const Value index = ir.or_(ir.shl(block, ir.c32(g.mask_count)), offset);
    if (coordinates.size() < 3 || in_blocks) return index;
    return ir.iadd(index, ir.imul(coordinates[2], ir.c32(g.layer_texels)));
}
}   // namespace

LinearTexel linear_texel(Builder& ir, std::span<const Value> coordinates, const LinearImage& image,
                         const std::optional<GuestTexelLayout>& guest) {
    const Value x = coordinates[0], y = coordinates[1];
    const bool arrayed = image.layers != 0;
    Value index;
    if (guest) {
        index = guest_index(ir, coordinates.first(arrayed ? 3u : 2u), *guest);
    } else {
        const Value row = arrayed ? ir.iadd(y, ir.imul(coordinates[2], ir.c32(image.height))) : y;
        index = ir.iadd(x, ir.imul(row, ir.c32(image.width)));
    }
    Value in_bounds = ir.booland_(ir.ult(x, ir.c32(image.width)), ir.ult(y, ir.c32(image.height)));
    if (arrayed) in_bounds = ir.booland_(in_bounds, ir.ult(coordinates[2], ir.c32(image.layers)));
    return {index, in_bounds};
}

LinearTexelIds emit_linear_texel(SpirvCompute& b, std::span<const uint32_t> coordinates,
                                 const LinearImage& image,
                                 const std::optional<GuestTexelLayout>& guest) {
    Block block;
    Builder ir(block);
    const size_t count = image.layers ? 3u : 2u;
    std::vector<Value> values;
    values.reserve(count);
    for (size_t k = 0; k < count; ++k) values.push_back(ir.input(Type::U32));
    const LinearTexel texel = linear_texel(ir, values, image, guest);
    const auto ids = emit_spirv(b, block, coordinates);
    return {ids[texel.index.index], ids[texel.in_bounds.index]};
}

}   // namespace prosper::gpu::ir
