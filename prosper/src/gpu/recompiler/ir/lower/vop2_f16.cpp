// Half-result source selection and destination placement; operation semantics live in ops/.
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/ir/lower/vector_lowering_internal.hpp"
#include "gpu/recompiler/ir/ops/vector_half.hpp"
#include "gpu/recompiler/ir/lower/float_output_modifiers.hpp"
#include "gpu/recompiler/ir/lower/half_fma_finite.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/ir/ops/vector_subword.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/ir/ops/float_source_modifier.hpp"
#include <array>
#include <cstdint>
namespace prosper::gpu::ir {
uint32_t Vop2Lowering::half_source(uint32_t raw, const Operand& operand, uint8_t sel, int k) {
    // An inline constant in a 16-bit operand carries its f16-width encoding
    // (float — exact even for 1/(2*pi)) or raw two's-complement bits (int:
    // inline 1 is the f16 denormal 0x0001, never 1.0). Register/scalar operands
    // carry packed halves and must be selected before abs/neg.
    uint32_t v =
        operand.kind == OperandKind::InlineFloat
            ? b.unpack_half(b.uconst(inline_float_f16_bits(operand.value)), 0)
        : operand.kind == OperandKind::InlineInt
            ? b.unpack_half(b.uconst(static_cast<uint32_t>(operand.value)), sel == 5 ? 1 : 0)
            : b.unpack_half(raw, sel == 5 ? 1 : 0);
    v = emit_f32_source(b, v, in.src_abs[k], in.src_neg[k]);
    return v;
}
// v_fmac_f16 (D = S0*S1 + D), v_fmamk_f16 (D = S0*K + S1) and v_fmaak_f16 (D = S0*S1 + K). They use
// the low halves, write the low half of D and keep its high half. K sits in the literal's low half.
bool Vop2Lowering::compute_half_fma(uint32_t& d) {
    if (in.opcode < 0x36 || in.opcode > 0x38 || in.has_sdwa || in.omod || in.clamp) return false;
    const uint32_t k = b.uconst(in.literal & 0xffffu);
    uint32_t dword = 0;
    const uint32_t first = inline_16bit_operand_dword(in.src[0], dword) ? b.uconst(dword) : a;
    const std::array<uint32_t, 3> raw = in.opcode == 0x36 ? std::array<uint32_t, 3>{first, c, old_d}
                                        : in.opcode == 0x37 ? std::array<uint32_t, 3>{first, k, c}
                                                            : std::array<uint32_t, 3>{first, c, k};
    const auto half = [&](uint32_t source) { return b.unpack_half(source, 0); };
    uint32_t r16 =
        b.pack_half_lo(b.fbin(Op_FAdd, b.fbin(Op_FMul, half(raw[0]), half(raw[1])), half(raw[2])));
    if (ok && use_half_fma_finite(b, in)) r16 = emit_low_half_fma_finite(b, raw, r16);
    d = emit_place_half(b, old_d, r16, false);
    return true;
}
bool Vop2Lowering::compute_f16(uint32_t& d) {
    if (compute_half_fma(d)) return true;
    if (const HalfOpDef* def = find_vector_half_op(in.fmt, in.opcode)) {
        if (!rdna2_instruction_effects(in.fmt, in.opcode).vdst_half) {
            d = emit_half_op(b, *def, a, c);
            return true;
        }
        const uint32_t x = half_source(a, in.src[0], in.sdwa_src0_sel, 0);
        const uint32_t y = half_source(c, in.src[1], in.sdwa_src1_sel, 1);
        const auto modifier = float_output_modifier(b, in, FloatResultWidth::F16, ok);
        const uint32_t r16 = emit_half_op(b, *def, x, y, in.clamp, modifier);
            // dst_sel==6 covers TWO encodings the decoder now distinguishes: the SDWA
            // DWORD+UNUSED_PAD form (zero-fill, has_sdwa) and the plain e32 form, whose
            // gfx10 contract writes [15:0] and PRESERVES [31:16] (the comment above always
            // said so; the code zero-filled both, corrupting live packed high halves).
        d = in.sdwa_dst_sel == 6 && in.has_sdwa
                ? r16
                : emit_place_half(b, old_d, r16, in.sdwa_dst_sel == 5);

        return true;
    }
    switch (in.opcode) {
        // Keep the legacy graph outside the bounded exact finite profile (#5225).
        case 0x3C: {   // v_pk_fmac_f16: packed dst += src0*src1
            auto fmac_half = [&](uint32_t half) {
                return b.fbin(Op_FAdd,
                              b.fbin(Op_FMul, b.unpack_half(a, half), b.unpack_half(c, half)),
                              b.unpack_half(old_d, half));
            };
            uint32_t lo = b.pack_half_lo(fmac_half(0));
            uint32_t hi = b.ibin(Op_ShiftLeftLogical, b.pack_half_lo(fmac_half(1)), b.uconst(16));
            d = b.ibin(Op_BitwiseOr, lo, hi);
            if (ok && use_half_fma_finite(b, in))
                d = emit_packed_fmac_half_finite(b, a, c, old_d, d);
            break;
        }

        default: return false;
    }
    return true;
}
}   // namespace prosper::gpu::ir
