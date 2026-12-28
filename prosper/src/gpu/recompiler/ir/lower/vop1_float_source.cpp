// VOP1 ABS and NEG on a binary32 source (vop1_float_source.hpp).
#include "gpu/recompiler/ir/lower/vop1_float_source.hpp"
#include "gpu/recompiler/ir/ops/float_source_modifier.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <cstdint>
namespace prosper::gpu::ir {
namespace {
// The VOP1 opcodes whose SRC0 is binary32 in AMD's RDNA2 machine-readable ISA, and V_MOV_B32.
// AMD 70648 on V_MOV_B32: "Floating-point modifiers are valid for this instruction if S0.u is a
// 32-bit floating point value", with `v_mov_b32 v0, -v1` as its example.
bool reads_f32(uint32_t opcode) {
    switch (opcode) {
        case 0x01:   // v_mov_b32
        case 0x07:   // v_cvt_u32_f32
        case 0x08:   // v_cvt_i32_f32
        case 0x0A:   // v_cvt_f16_f32
        case 0x0C:   // v_cvt_rpi_i32_f32
        case 0x0D:   // v_cvt_flr_i32_f32
        case 0x10:   // v_cvt_f64_f32
        case 0x20:   // v_fract_f32
        case 0x21:   // v_trunc_f32
        case 0x22:   // v_ceil_f32
        case 0x23:   // v_rndne_f32
        case 0x24:   // v_floor_f32
        case 0x25:   // v_exp_f32
        case 0x27:   // v_log_f32
        case 0x2A:   // v_rcp_f32
        case 0x2B:   // v_rcp_iflag_f32
        case 0x2E:   // v_rsq_f32
        case 0x33:   // v_sqrt_f32
        case 0x35:   // v_sin_f32
        case 0x36:   // v_cos_f32
        case 0x3F:   // v_frexp_exp_i32_f32
        case 0x40:   // v_frexp_mant_f32
            return true;
        default: return false;
    }
}
}   // namespace
bool lower_vop1_float_source(SpirvCompute& b, const Rdna2Inst& in, uint32_t& a) {
    if (!in.src_abs[0] && !in.src_neg[0]) return true;
    // v_cvt_f32_f16 and the f16 unary family modify the half they select, which their own lowerings
    // unpack later.
    if (in.opcode == 0x0B || vop1_is_f16_unary(in.opcode)) return true;
    if (!reads_f32(in.opcode)) {
        // An integer or untyped source has no sign bit to change ("Input and output modifiers not
        // supported", V_NOT_B32, V_BFREV_B32, V_READFIRSTLANE_B32), and in a packed half it is
        // bit 15, not bit 31. No lowering handles either, so refuse.
        b.stage_reject_pc = in.pc;
        b.stage_reject_reason = "vop1-source-modifier-without-f32-source";
        return false;
    }
    a = emit_f32_source(b, a, in.src_abs[0], in.src_neg[0]);
    return true;
}
}   // namespace prosper::gpu::ir
