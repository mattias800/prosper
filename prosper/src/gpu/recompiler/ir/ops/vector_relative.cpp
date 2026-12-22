// vector_relative.cpp — M0-relative VGPR moves (vector_relative.hpp).
#include "gpu/recompiler/ir/ops/vector_relative.hpp"

#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace prosper::gpu::ir {

Value movrels_b32(Builder& ir, Value m0, std::span<const uint32_t> offsets,
                  std::span<const Value> words) {
    Value d = ir.c32(0);
    for (size_t k = 0; k < words.size(); ++k)
        d = ir.select(ir.ieq(m0, ir.c32(offsets[k])), words[k], d);
    return d;
}

Value movreld_b32(Builder& ir, Value m0, uint32_t offset, Value source, Value old) {
    return ir.select(ir.ieq(m0, ir.c32(offset)), source, old);
}

uint32_t emit_movrels_b32(SpirvCompute& b, uint32_t m0, std::span<const RelativeWord> words) {
    Block block;
    Builder ir(block);
    const Value index = ir.input(Type::U32);
    std::vector<uint32_t> offsets, ids{m0};
    std::vector<Value> values;
    for (const RelativeWord& word : words) {
        offsets.push_back(word.offset);
        ids.push_back(word.id);
        values.push_back(ir.input(Type::U32));
    }
    const Value d = movrels_b32(ir, index, offsets, values);
    return emit_spirv(b, block, ids)[d.index];
}

uint32_t emit_movreld_b32(SpirvCompute& b, uint32_t m0, uint32_t offset, uint32_t source,
                          uint32_t old) {
    Block block;
    Builder ir(block);
    const Value index = ir.input(Type::U32), s0 = ir.input(Type::U32), kept = ir.input(Type::U32);
    const Value d = movreld_b32(ir, index, offset, s0, kept);
    return emit_spirv(b, block, std::array<uint32_t, 3>{m0, source, old})[d.index];
}

}   // namespace prosper::gpu::ir
