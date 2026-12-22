// scalar_bit_write.cpp — S_BITSET0/1_B32 (scalar_bit_write.hpp).
#include "gpu/recompiler/ir/ops/scalar_bit_write.hpp"

#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"

namespace prosper::gpu::ir {

Value bitset_b32(Builder& ir, Value old, const std::function<Value()>& selector, bool set) {
    const Value bit = ir.and_(selector(), ir.c32(31));
    const Value mask = ir.shl(ir.c32(1), bit);
    return set ? ir.or_(old, mask) : ir.and_(old, ir.not_(mask));
}

uint32_t emit_bitset_b32(SpirvCompute& b, uint32_t old, const std::function<uint32_t()>& selector,
                         bool set) {
    Block block;
    Builder ir(block);
    const Value d = bitset_b32(ir, ir.input(Type::U32), [&] { return ir.input(Type::U32); }, set);
    return emit_spirv_resolving_inputs(
        b, block, [&](uint32_t slot) { return slot == 0 ? old : selector(); })[d.index];
}

}   // namespace prosper::gpu::ir
