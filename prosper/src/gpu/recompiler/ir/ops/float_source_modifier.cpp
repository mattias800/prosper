// AMD's RDNA2 machine-readable ISA: ABS "take the floating-point absolute value of the N'th input
// operand. This is applied before negation"; NEG "take the floating-point negation [...]. This is
// applied after absolute value". `0 - x` is not that negation: it gives +0 for +0, may flush a
// subnormal and need not keep a NaN's payload.
#include "gpu/recompiler/ir/ops/float_source_modifier.hpp"
#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"
#include "gpu/recompiler/ir/ir.hpp"
#include <array>
#include <cstdint>
namespace prosper::gpu::ir {
namespace {
using Build = Value (*)(Builder&, Value, bool, bool);
Value sign_bit_modifiers(Builder& ir, Value bits, bool absolute, bool negate, uint32_t sign) {
    // -|x| sets the sign bit: the same bits as clearing and then flipping it, in one operation.
    if (absolute && negate) return ir.or_(bits, ir.c32(sign));
    if (absolute) return ir.and_(bits, ir.c32(sign - 1));
    return negate ? ir.xor_(bits, ir.c32(sign)) : bits;
}
uint32_t emit(SpirvCompute& b, Build build, uint32_t bits, bool absolute, bool negate) {
    if (!absolute && !negate) return bits;
    Block block;
    Builder ir(block);
    const auto result = build(ir, ir.input(Type::U32), absolute, negate);
    return emit_spirv(b, block, std::array{bits})[result.index];
}
}   // namespace
Value build_f32_source(Builder& ir, Value bits, bool absolute, bool negate) {
    return sign_bit_modifiers(ir, bits, absolute, negate, 0x80000000u);
}
Value build_f16_source(Builder& ir, Value bits, bool absolute, bool negate) {
    return sign_bit_modifiers(ir, bits, absolute, negate, 0x8000u);
}
uint32_t emit_f32_source(SpirvCompute& b, uint32_t bits, bool absolute, bool negate) {
    return emit(b, build_f32_source, bits, absolute, negate);
}
uint32_t emit_f16_source(SpirvCompute& b, uint32_t bits, bool absolute, bool negate) {
    return emit(b, build_f16_source, bits, absolute, negate);
}
}   // namespace prosper::gpu::ir
