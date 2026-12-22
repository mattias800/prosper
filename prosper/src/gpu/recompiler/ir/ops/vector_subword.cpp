// vector_subword.cpp — sub-dword source selects and destination merges (vector_subword.hpp).
#include "gpu/recompiler/ir/ops/vector_subword.hpp"

#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"

#include <array>

namespace prosper::gpu::ir {

Value extract_field(Builder& ir, const std::function<Value()>& raw, SubwordField field,
                    bool sign_extend) {
    return sign_extend ? ir.bfe_s(raw(), ir.c32(field.offset), ir.c32(field.width))
                       : ir.bfe_u(raw(), ir.c32(field.offset), ir.c32(field.width));
}

Value select_half(Builder& ir, Value raw, bool high) {
    return ir.and_(high ? ir.lshr(raw, ir.c32(16)) : raw, ir.c32(0xffffu));
}

Value place_half(Builder& ir, Value old, const std::function<Value()>& half, bool high) {
    return high ? ir.or_(ir.and_(old, ir.c32(0x0000ffffu)), ir.shl(half(), ir.c32(16)))
                : ir.or_(ir.and_(old, ir.c32(0xffff0000u)), half());
}

Value place_field(Builder& ir, Value old, Value result, SubwordField field, bool preserve) {
    const uint32_t low_mask = (1u << field.width) - 1u;
    const Value placed = ir.shl(ir.and_(result, ir.c32(low_mask)), ir.c32(field.offset));
    return preserve ? ir.or_(ir.and_(old, ir.c32(~(low_mask << field.offset))), placed) : placed;
}

uint32_t emit_extract_field(SpirvCompute& b, const SubwordReader& raw, SubwordField field,
                            bool sign_extend) {
    Block block;
    Builder ir(block);
    const Value d = extract_field(ir, [&] { return ir.input(Type::U32); }, field, sign_extend);
    return emit_spirv_resolving_inputs(b, block, [&](uint32_t) { return raw(); })[d.index];
}

uint32_t emit_extract_field(SpirvCompute& b, uint32_t raw, SubwordField field, bool sign_extend) {
    return emit_extract_field(b, [raw] { return raw; }, field, sign_extend);
}

uint32_t emit_select_half(SpirvCompute& b, uint32_t raw, bool high) {
    Block block;
    Builder ir(block);
    const Value d = select_half(ir, ir.input(Type::U32), high);
    return emit_spirv(b, block, std::array<uint32_t, 1>{raw})[d.index];
}

uint32_t emit_place_half(SpirvCompute& b, uint32_t old, const SubwordReader& half, bool high) {
    Block block;
    Builder ir(block);
    const Value d = place_half(ir, ir.input(Type::U32), [&] { return ir.input(Type::U32); }, high);
    return emit_spirv_resolving_inputs(
        b, block, [&](uint32_t slot) { return slot == 0 ? old : half(); })[d.index];
}

uint32_t emit_place_half(SpirvCompute& b, uint32_t old, uint32_t half, bool high) {
    return emit_place_half(b, old, [half] { return half; }, high);
}

uint32_t emit_place_field(SpirvCompute& b, uint32_t old, uint32_t result, SubwordField field,
                          bool preserve) {
    Block block;
    Builder ir(block);
    const Value previous = ir.input(Type::U32), value = ir.input(Type::U32);
    const Value d = place_field(ir, previous, value, field, preserve);
    return emit_spirv(b, block, std::array<uint32_t, 2>{old, result})[d.index];
}

}   // namespace prosper::gpu::ir
