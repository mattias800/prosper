// vopc_compare_values.cpp — the per-lane comparison value of each VOPC opcode not yet defined in
// ir/ops (moved verbatim from emit_alu's VOPC switch). Each group is one function; a group that
// moves onto an ir/ops definition is deleted from here (HOW_TO_ADD_A_FAMILY.md, "Mask-writing
// compares").
#include "gpu/recompiler/ir/lower/vopc_lowering_internal.hpp"
#include "gpu/recompiler/ir/ops/vector_compare.hpp"
#include "gpu/recompiler/ir/ops/float_source_modifier.hpp"

namespace prosper::gpu::ir {

uint32_t VopcLowering::compare_value() {
    // A value override is a guest fact the proof passes read, emitted INSTEAD of the relation
    // (zero_compare, magnitude_compare). Only the f32 EQ/NEQ and LE/GE compares produce one.
    if (zero_cmp) return zero_cmp;
    if (magnitude_cmp) return magnitude_cmp;
    // Definitions with prepared sources consume them after the value overrides.
    if ((eff >= 0xc8 && eff <= 0xcf) || (eff >= 0xe8 && eff <= 0xef)) return compare_f16();
    switch (eff) {
        case 0x88: return compare_class_f32();
        case 0x8f: return compare_class_f16();
        case 0xa8: return compare_class_f64();
        default: break;
    }
    // Opcodes with an ir/ops definition (ops/vector_compare_*.cpp). A 64-bit group reads the
    // source halves integer64_halves prepared in lower().
    if (const VectorCompareDef* def = find_vector_compare(eff)) {
        if (def->pair_sources)
            return emit_vector_compare_pairs(b, *def, a64.lo, a64.hi, c64.lo, c64.hi);
        return emit_vector_compare(b, *def, a, c);
    }
    ok = false;
    return 0;
}

uint32_t VopcLowering::compare_class_f32() {
    // CLASS tests the raw IEEE-754 category rather than doing a floating-point
    // comparison. Keep this entirely in the integer domain so signalling/quiet
    // NaNs and the sign of zero/NaN survive on every SPIR-V target.
    const uint32_t class_raw = emit_f32_source(b, ra, in.src_abs[0], in.src_neg[0]);
    if (const VectorCompareDef* def = find_vector_compare(eff))
        return emit_vector_compare(b, *def, class_raw, rc);
    ok = false;
    return 0;
}

// An inline constant supplies its half; a float would not survive the trip through f32 as a NaN.
uint32_t VopcLowering::compare_class_f16() {
    const auto half = [&](int k, uint32_t raw, uint8_t sel) {
        if (in.src[k].kind == OperandKind::InlineFloat)
            return b.uconst(inline_float_f16_bits(in.src[k].value));
        return sel == 5u ? b.ibin(Op_ShiftRightLogical, raw, b.uconst(16))
                         : b.ibin(Op_BitwiseAnd, raw, b.uconst(0xffffu));
    };
    uint32_t value = half(0, ra, in.sdwa_src0_sel);
    if (in.src_abs[0]) value = b.ibin(Op_BitwiseAnd, value, b.uconst(0x7fffu));
    if (in.src_neg[0]) value = b.ibin(Op_BitwiseXor, value, b.uconst(0x8000u));
    return emit_vector_compare(b, *find_vector_compare(eff), value, half(1, rc, in.sdwa_src1_sel));
}

// f16 compares (0xC8-0xCF and 0xE8-0xEF; cmpx at +0x10 folds here too — DOLL's title
// post PSes: `v_cmp_lt_f16_sdwa s6, 0, v7`). VERIFIED(round-trip llvm-mc gfx1030:
// v_cmp_lt/eq/le/gt/lg/ge_f16 = VOPC 0xC9-0xCE, v_cmp_ngt_f16 = 0xEB). The f16 value lives in the source's
// LOW half — unpack to f32 and compare there (exact: f16 order-embeds into f32); an
// inline FLOAT constant is already an f32 value, so it is used directly. abs/neg
// modifiers are applied after conversion (equivalent, conversion is monotone/exact).
uint32_t VopcLowering::compare_f16() {
    auto f16v = [&](int k, uint32_t raw) -> uint32_t {
        // Inline constants supply their 16-bit operand encoding: floats the f16
        // pattern (0x3C00 for 1.0), ints raw two's-complement low bits (1 -> the
        // f16 denormal 0x0001). Reading the raw f32-pattern (float) or the value as
        // full-width f32 BITS (int) modeled a different number than hardware.
        uint32_t v = in.src[k].kind == OperandKind::InlineFloat
                         ? b.unpack_half(b.uconst(inline_float_f16_bits(in.src[k].value)), 0)
                   : in.src[k].kind == OperandKind::InlineInt
                         ? b.unpack_half(b.uconst(static_cast<uint32_t>(in.src[k].value)), 0)
                         : b.unpack_half(raw, in.sdwa_src0_sel == 5u && k == 0 ? 1u :
                                              in.sdwa_src1_sel == 5u && k == 1 ? 1u : 0u);
        v = emit_f32_source(b, v, in.src_abs[k], in.src_neg[k]);
        return v;
    };
    uint32_t ha = f16v(0, ra), hc = f16v(1, rc);
    if (const VectorCompareDef* def = find_vector_compare(eff))
        return emit_vector_compare(b, *def, ha, hc);
    ok = false;
    return 0;
}

} // namespace prosper::gpu::ir
