// Preserve selected-half source handling; shared IR owns only the whole-dword value.
#include "gpu/recompiler/ir/lower/vop3_pack16_lowering.hpp"
#include "gpu/recompiler/ir/lower/vop3_pack16_lowering_internal.hpp"
#include "gpu/recompiler/ir/ops/vector_pack16.hpp"
#include "gpu/recompiler/ir/ops/vector_ternary_integer.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/ir/ops/vector_subword.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <cstdint>
namespace prosper::gpu::ir {
uint32_t Vop3Pack16Lowering::packed_half(int k) {
    const Operand& operand = in.src[k];
    // OPSEL[k] selects a half of an inline constant exactly as it does of a
    // register — see inline_16bit_operand_dword. Both inline branches used to
    // ignore it, so `1.0` read 0x3c00 and inline `1` read 1 from the HIGH half
    // where hardware reads 0 (#2119, kernel 32r14d).
    const uint32_t sel = (in.vop3p_opsel >> k) & 1u;
    uint32_t inline_dword;
    if (inline_16bit_operand_dword(operand, inline_dword))
        return b.uconst((inline_dword >> (16u * sel)) & 0xFFFFu);
    return emit_extract_field(b, [&] { return val(operand); }, half_field(sel != 0), false);
}
bool Vop3Pack16Lowering::lower() {
    const auto* def = find_vector_pack16_op(in.fmt, in.opcode);
    if (!def) return false;
    if (in.clamp || in.omod) {
        ok = false;
        return true;
    }
    // ABS and NEG act on the sign of the selected half; every other bit is copied.
    vreg[in.dst.value] = emit_ternary_integer_op(b, *def, [&](uint32_t slot) {
        uint32_t half = packed_half(static_cast<int>(slot));
        if (in.src_abs[slot]) half = b.ibin(Op_BitwiseAnd, half, b.uconst(0x7fffu));
        if (in.src_neg[slot]) half = b.ibin(Op_BitwiseXor, half, b.uconst(0x8000u));
        return half;
    });
    return true;
}
bool lower_vop3_pack16(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok,
                       bool allow_wave) {
    if (in.fmt != Rdna2Format::VOP3) return false;
    return Vop3Pack16Lowering({b, rs, in, ok, allow_wave}).lower();
}
}   // namespace prosper::gpu::ir
