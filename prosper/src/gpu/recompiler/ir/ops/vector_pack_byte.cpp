// AMD 70648 12.12, V_CVT_PK_U8_F32: "convert float s0 to unsigned byte, inserted at byte s1[1:0] of
// s2". The manual does not say how it rounds.
// CONFIDENCE: HIGH -- measured on an RDNA 3.5 GPU with tools/re/isa_probe: 0.5 gives 0, 1.5 gives 2,
// 2.5 gives 2 and 254.5 gives 254, so it rounds to nearest even where V_CVT_U32_F32 truncates; NaN
// and negative numbers give 0, everything above 255 gives 255, and S1 counts modulo 4.
#include "gpu/recompiler/ir/ops/vector_pack_byte.hpp"
#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/ir.hpp"
#include "gpu/recompiler/ir/ops/vector_ternary_integer.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <cstdint>
#include <span>
namespace prosper::gpu::ir {
namespace {
constexpr TernaryIntegerDef kDefs[] = {
    {Rdna2Format::VOP3, 0x15e,
     [](Builder& ir, const TernaryInputs& x) {
         const Value byte = ir.umin(ir.f32_to_u32_sat(ir.f32roundeven(x.s0())), ir.c32(0xff));
         const Value shift = ir.shl(ir.and_(x.s1(), ir.c32(3)), ir.c32(3));
         const Value kept = ir.and_(x.s2(), ir.not_(ir.shl(ir.c32(0xff), shift)));
         return ir.or_(kept, ir.shl(byte, shift));
     }},
};
}   // namespace
std::span<const TernaryIntegerDef> vector_pack_byte_defs() {
    return kDefs;
}
const TernaryIntegerDef* find_vector_pack_byte_op(Rdna2Format fmt, uint32_t opcode) {
    for (const auto& def : kDefs)
        if (def.fmt == fmt && def.opcode == opcode) return &def;
    return nullptr;
}
}   // namespace prosper::gpu::ir
