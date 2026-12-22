// vector_mask_count.cpp — V_MBCNT over a mask word (vector_mask_count.hpp).
#include "gpu/recompiler/ir/ops/vector_mask_count.hpp"

#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"

#include <array>

namespace prosper::gpu::ir {
namespace {
// How many bits of this half lie below the lane: 0..32.
Value bits_below(Builder& ir, Value lane, bool lo) {
    const Value high = ir.uge(lane, ir.c32(32));
    return lo ? ir.select(high, ir.c32(32), lane)
              : ir.select(high, ir.isub(lane, ir.c32(32)), ir.c32(0));
}
}   // namespace

Value mbcnt_all_ones(Builder& ir, Value lane, const std::function<Value()>& accumulator, bool lo) {
    const Value count = bits_below(ir, lane, lo);
    return ir.iadd(accumulator(), count);
}

Value mbcnt_word(Builder& ir, Value mask, Value accumulator, Value lane, bool lo) {
    const Value width = bits_below(ir, lane, lo);
    // Both OpSelect operands are evaluated, so the shift itself is masked: a shift by 32 is
    // undefined.
    const Value partial = ir.isub(ir.shl(ir.c32(1), ir.and_(width, ir.c32(31))), ir.c32(1));
    const Value prefix = ir.select(ir.ieq(width, ir.c32(32)), ir.c32(UINT32_MAX), partial);
    const Value count = ir.bit_count(ir.and_(mask, prefix));
    return ir.iadd(accumulator, count);
}

uint32_t emit_mbcnt_all_ones(SpirvCompute& b, uint32_t lane,
                             const std::function<uint32_t()>& accumulator, bool lo) {
    Block block;
    Builder ir(block);
    const Value d =
        mbcnt_all_ones(ir, ir.input(Type::U32), [&] { return ir.input(Type::U32); }, lo);
    return emit_spirv_resolving_inputs(
        b, block, [&](uint32_t slot) { return slot == 0 ? lane : accumulator(); })[d.index];
}

uint32_t emit_mbcnt_word(SpirvCompute& b, uint32_t mask, uint32_t accumulator, uint32_t lane,
                         bool lo) {
    Block block;
    Builder ir(block);
    const Value m = ir.input(Type::U32), acc = ir.input(Type::U32), l = ir.input(Type::U32);
    const Value d = mbcnt_word(ir, m, acc, l, lo);
    return emit_spirv(b, block, std::array<uint32_t, 3>{mask, accumulator, lane})[d.index];
}

}   // namespace prosper::gpu::ir
