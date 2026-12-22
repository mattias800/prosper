// image_linear_index.cpp — flat texel index and bound (image_linear_index.hpp).
#include "gpu/recompiler/ir/ops/image_linear_index.hpp"

#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"

#include <vector>

namespace prosper::gpu::ir {

LinearTexel linear_texel(Builder& ir, std::span<const Value> coordinates,
                         const LinearImage& image) {
    const Value x = coordinates[0], y = coordinates[1];
    const bool arrayed = image.layers != 0;
    const Value row = arrayed ? ir.iadd(y, ir.imul(coordinates[2], ir.c32(image.height))) : y;
    const Value index = ir.iadd(x, ir.imul(row, ir.c32(image.width)));
    Value in_bounds = ir.booland_(ir.ult(x, ir.c32(image.width)), ir.ult(y, ir.c32(image.height)));
    if (arrayed) in_bounds = ir.booland_(in_bounds, ir.ult(coordinates[2], ir.c32(image.layers)));
    return {index, in_bounds};
}

LinearTexelIds emit_linear_texel(SpirvCompute& b, std::span<const uint32_t> coordinates,
                                 const LinearImage& image) {
    Block block;
    Builder ir(block);
    const size_t count = image.layers ? 3u : 2u;
    std::vector<Value> values;
    values.reserve(count);
    for (size_t k = 0; k < count; ++k) values.push_back(ir.input(Type::U32));
    const LinearTexel texel = linear_texel(ir, values, image);
    const auto ids = emit_spirv(b, block, coordinates);
    return {ids[texel.index.index], ids[texel.in_bounds.index]};
}

}   // namespace prosper::gpu::ir
