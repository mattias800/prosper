// spirv_emitter.cpp — the SPIR-V half of each IR opcode's definition (see ir.hpp).
#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"
#include "gpu/recompiler/ir/ir.hpp"

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <span>
#include <bit>
#include <vector>
#include <cstdio>
#include <cstdlib>

namespace prosper::gpu::ir {

namespace {

uint32_t emit_one(SpirvCompute& b, const Inst& inst, const uint32_t* x) {
    switch (inst.op) {
        case Opcode::Input: break;
        case Opcode::ConstU32: return b.uconst(inst.imm);
        case Opcode::ConstTrue: return b.btrue();
        case Opcode::ConstFalse: return b.bfalse();
        case Opcode::BoolAnd: return b.land(x[0], x[1]);
        case Opcode::BoolOr: return b.lor(x[0], x[1]);
        case Opcode::BoolNot: return b.logical_not(x[0]);
        case Opcode::F32Eq: return b.fcmp(Op_FOrdEqual, x[0], x[1]);
        case Opcode::F32Abs: return b.fext1(Glsl_FAbs, x[0]);
        case Opcode::F32Lt: return b.fcmp(Op_FOrdLessThan, x[0], x[1]);
        case Opcode::F32UnordNe: return b.fcmp(Op_FUnordNotEqual, x[0], x[1]);
        case Opcode::F32Le: return b.fcmp(Op_FOrdLessThanEqual, x[0], x[1]);
        case Opcode::F32Gt: return b.fcmp(Op_FOrdGreaterThan, x[0], x[1]);
        case Opcode::F32Lg: return b.fcmp(Op_FOrdNotEqual, x[0], x[1]);
        case Opcode::F32UnordLt: return b.fcmp(Op_FUnordLessThan, x[0], x[1]);
        case Opcode::F32UnordEq: return b.fcmp(Op_FUnordEqual, x[0], x[1]);
        case Opcode::F32UnordLe: return b.fcmp(Op_FUnordLessThanEqual, x[0], x[1]);
        case Opcode::F32UnordGt: return b.fcmp(Op_FUnordGreaterThan, x[0], x[1]);
        case Opcode::F32UnordGe: return b.fcmp(Op_FUnordGreaterThanEqual, x[0], x[1]);
        case Opcode::F32Clamp01: return b.clamp01(x[0]);
        case Opcode::F32Ldexp: return b.ldexp_f32_bits(x[0], x[1]);
        case Opcode::PackNorm16:
            return b.pack_norm(x[0], 16, inst.imm == 1, inst.imm == 1 ? 32767.0f : 65535.0f);
        case Opcode::NormalizeField: {
            const bool is_signed = inst.imm >> 31;
            const float norm = std::bit_cast<float>(inst.imm & 0x7fffffffu);
            const uint32_t converted = is_signed ? b.cvt_i2f(x[0]) : b.cvt_u2f(x[0]);
            const uint32_t value = b.fbin(Op_FDiv, converted, b.bcu(b.fconstf(norm)));
            return is_signed ? b.fext2(Glsl_FMax, value, b.bcu(b.fconstf(-1.0f))) : value;
        }
        case Opcode::PackHalfLo: return b.pack_half_lo(x[0]);
        case Opcode::ImagePackHalfLo: return b.pack_half_lo_unspecified(x[0]);
        case Opcode::ImagePackHalf2: return b.pack_half2x16(x[0], x[1]);
        case Opcode::PackNormalizedField: {
            const uint32_t width = inst.imm & 31u;
            const bool is_signed = (inst.imm & 0x100u) != 0;
            const float norm = static_cast<float>((1u << (width - is_signed)) - 1);
            return b.pack_norm(x[0], width, is_signed, norm);
        }
        case Opcode::PackUnsignedFloat: return b.pack_ufloat(x[0], inst.imm);
        case Opcode::F32Add: return b.fbin(Op_FAdd, x[0], x[1]);
        case Opcode::F32Sub: return b.fbin(Op_FSub, x[0], x[1]);
        case Opcode::F32Mul: return b.fbin(Op_FMul, x[0], x[1]);
        case Opcode::F32Fma: return b.fma(x[0], x[1], x[2]);
        case Opcode::F32AddNoContraction: return b.fbin_no_contraction(Op_FAdd, x[0], x[1]);
        case Opcode::F32MulNoContraction: return b.fbin_no_contraction(Op_FMul, x[0], x[1]);
        case Opcode::F32Min: return b.fext2(Glsl_FMin, x[0], x[1]);
        case Opcode::F32Max: return b.fext2(Glsl_FMax, x[0], x[1]);
        case Opcode::F32NMin: return b.fext2(Glsl_NMin, x[0], x[1]);
        case Opcode::F32NMax: return b.fext2(Glsl_NMax, x[0], x[1]);
        case Opcode::FfbhU32: return b.ffbh_u32(x[0]);
        case Opcode::FindUMsbU32: return b.find_umsb(x[0]);
        case Opcode::F32Fract: return b.fext1(Glsl_Fract, x[0]);
        case Opcode::F32Trunc: return b.fext1(Glsl_Trunc, x[0]);
        case Opcode::F32Ceil: return b.fext1(Glsl_Ceil, x[0]);
        case Opcode::F32RoundEven: return b.fext1(Glsl_RoundEven, x[0]);
        case Opcode::F32Floor: return b.fext1(Glsl_Floor, x[0]);
        case Opcode::F32Exp2: return b.fext1(Glsl_Exp2, x[0]);
        case Opcode::F32Log2: return b.fext1(Glsl_Log2, x[0]);
        case Opcode::F32Rcp: return b.frcp(x[0]);
        case Opcode::F32InverseSqrt: return b.fext1(Glsl_InverseSqrt, x[0]);
        case Opcode::F32Sqrt: return b.fext1(Glsl_Sqrt, x[0]);
        case Opcode::F32Sin: return b.fext1(Glsl_Sin, x[0]);
        case Opcode::F32Cos: return b.fext1(Glsl_Cos, x[0]);
        case Opcode::I32ToF32: return b.cvt_i2f(x[0]);
        case Opcode::U32ToF32: return b.cvt_u2f(x[0]);
        case Opcode::F32ToU32Sat: return b.cvt_f2u(x[0]);
        case Opcode::F32ToI32Sat: return b.cvt_f2i(x[0]);
        case Opcode::BfeS: return b.bfe_s(x[0], x[1], x[2]);
        case Opcode::UnpackHalf: return b.unpack_half(x[0], inst.imm);
        case Opcode::FormatUnpackHalf: return b.unpack_format_half(x[0], inst.imm);
        case Opcode::F32Ge: return b.fcmp(Op_FOrdGreaterThanEqual, x[0], x[1]);
        case Opcode::IAdd: return b.ibin(Op_IAdd, x[0], x[1]);
        case Opcode::ISub: return b.ibin(Op_ISub, x[0], x[1]);
        case Opcode::IMul: return b.ibin(Op_IMul, x[0], x[1]);
        case Opcode::UDiv: return b.ibin(Op_UDiv, x[0], x[1]);
        case Opcode::UMulHi: return b.umul_hi(x[0], x[1]);
        case Opcode::SMulHi: return b.smul_hi(x[0], x[1]);
        case Opcode::And: return b.ibin(Op_BitwiseAnd, x[0], x[1]);
        case Opcode::Or: return b.ibin(Op_BitwiseOr, x[0], x[1]);
        case Opcode::Xor: return b.ibin(Op_BitwiseXor, x[0], x[1]);
        case Opcode::Not: return b.iun(Op_Not, x[0]);
        case Opcode::BitReverse: return b.iun(Op_BitReverse, x[0]);
        case Opcode::BitCount: return b.iun(Op_BitCount, x[0]);
        case Opcode::Shl: return b.ibin(Op_ShiftLeftLogical, x[0], x[1]);
        case Opcode::LShr: return b.ibin(Op_ShiftRightLogical, x[0], x[1]);
        case Opcode::AShr: return b.sbin(Op_ShiftRightArithmetic, x[0], x[1]);
        case Opcode::SMin: return b.sext2(Glsl_SMin, x[0], x[1]);
        case Opcode::SMax: return b.sext2(Glsl_SMax, x[0], x[1]);
        case Opcode::UMin: return b.uext2(Glsl_UMin, x[0], x[1]);
        case Opcode::UMax: return b.uext2(Glsl_UMax, x[0], x[1]);
        case Opcode::BfeU: return b.bfe_u(x[0], x[1], x[2]);
        case Opcode::Select: return b.sel(x[0], x[1], x[2]);
        case Opcode::BoolSelect: return b.bsel(x[0], x[1], x[2]);
        case Opcode::IEq: return b.ucmp(Op_IEqual, x[0], x[1]);
        case Opcode::INe: return b.ucmp(Op_INotEqual, x[0], x[1]);
        case Opcode::ULt: return b.ucmp(Op_ULessThan, x[0], x[1]);
        case Opcode::ULe: return b.ucmp(Op_ULessThanEqual, x[0], x[1]);
        case Opcode::UGt: return b.ucmp(Op_UGreaterThan, x[0], x[1]);
        case Opcode::UGe: return b.ucmp(Op_UGreaterThanEqual, x[0], x[1]);
        case Opcode::SLt: return b.scmp(Op_SLessThan, x[0], x[1]);
        case Opcode::SLe: return b.scmp(Op_SLessThanEqual, x[0], x[1]);
        case Opcode::SGt: return b.scmp(Op_SGreaterThan, x[0], x[1]);
        case Opcode::SGe: return b.scmp(Op_SGreaterThanEqual, x[0], x[1]);
        // 64-bit words: SpirvCompute's u64 helpers. ucmp passes its operands through unchanged
        // (scmp would bitcast them to a 32-bit signed type, which is why there is no S64 relation).
        case Opcode::PackU64: return b.u64_from_lohi(x[0], x[1]);
        case Opcode::U64Lo: return b.u64_lo(x[0]);
        case Opcode::U64Hi: return b.u64_hi(x[0]);
        case Opcode::U64Eq: return b.ucmp(Op_IEqual, x[0], x[1]);
        case Opcode::U64Ne: return b.ucmp(Op_INotEqual, x[0], x[1]);
        case Opcode::U64Lt: return b.ucmp(Op_ULessThan, x[0], x[1]);
        case Opcode::U64Le: return b.ucmp(Op_ULessThanEqual, x[0], x[1]);
        case Opcode::U64Gt: return b.ucmp(Op_UGreaterThan, x[0], x[1]);
        case Opcode::U64Ge: return b.ucmp(Op_UGreaterThanEqual, x[0], x[1]);
        case Opcode::U64Shl: return b.u64_shift(Op_ShiftLeftLogical, x[0], x[1]);
        case Opcode::U64LShr: return b.u64_shift(Op_ShiftRightLogical, x[0], x[1]);
        case Opcode::U64AShr: return b.u64_shift(Op_ShiftRightArithmetic, x[0], x[1]);
        case Opcode::U64Bfe: return b.bfe_u64(x[0], x[1], x[2]);
        // Binary64 relations: bitcast both U64 words to OpTypeFloat 64 (SpirvCompute::fcmp64).
        case Opcode::F64Lt: return b.fcmp64(Op_FOrdLessThan, x[0], x[1]);
        case Opcode::F64Eq: return b.fcmp64(Op_FOrdEqual, x[0], x[1]);
        case Opcode::F64Le: return b.fcmp64(Op_FOrdLessThanEqual, x[0], x[1]);
        case Opcode::F64Gt: return b.fcmp64(Op_FOrdGreaterThan, x[0], x[1]);
        case Opcode::F64Lg: return b.fcmp64(Op_FOrdNotEqual, x[0], x[1]);
        case Opcode::F64Ge: return b.fcmp64(Op_FOrdGreaterThanEqual, x[0], x[1]);
        case Opcode::F64UnordLt: return b.fcmp64(Op_FUnordLessThan, x[0], x[1]);
        case Opcode::F64UnordEq: return b.fcmp64(Op_FUnordEqual, x[0], x[1]);
        case Opcode::F64UnordLe: return b.fcmp64(Op_FUnordLessThanEqual, x[0], x[1]);
        case Opcode::F64UnordGt: return b.fcmp64(Op_FUnordGreaterThan, x[0], x[1]);
        case Opcode::F64UnordNe: return b.fcmp64(Op_FUnordNotEqual, x[0], x[1]);
        case Opcode::F64UnordGe: return b.fcmp64(Op_FUnordGreaterThanEqual, x[0], x[1]);
        // Cross-lane: SubgroupLocalInvocationId and OpGroupNonUniformShuffle. Each helper also
        // raises the module's subgroup contract (at least a quad), as the pre-IR calls did.
        case Opcode::LaneId: return b.subgroup_local_id();
        case Opcode::Shuffle: return b.subgroup_shuffle(x[0], x[1]);
        case Opcode::QuadBroadcast: return b.fragment_quad_broadcast(b.t_u32, x[0], inst.imm);
        case Opcode::QuadBroadcastBool: return b.fragment_quad_broadcast(b.t_bool, x[0], inst.imm);
    }
    std::fprintf(stderr, "[ir] emit_one reached an input\n");   // emit_spirv binds inputs itself
    std::abort();
}

} // namespace

namespace {
template <class InputReader>
std::vector<uint32_t> emit_block(SpirvCompute& b, const Block& block,
                                 const InputReader& read_input) {
    std::vector<uint32_t> ids(block.size(), 0);
    for (size_t i = 0; i < block.size(); ++i) {
        const Inst& inst = block.insts()[i];
        if (inst.op == Opcode::Input) {
            ids[i] = read_input(inst.imm);
            continue;
        }
        uint32_t args[3] = {0, 0, 0};
        for (uint8_t slot = 0; slot < opcode_info(inst.op).arity; ++slot)
            args[slot] = ids[inst.args[slot].index];
        ids[i] = emit_one(b, inst, args);
    }
    return ids;
}
}   // namespace
std::vector<uint32_t> emit_spirv(SpirvCompute& b, const Block& block,
                                 std::span<const uint32_t> inputs) {
    return emit_block(b, block,
                      [inputs](uint32_t slot) { return slot < inputs.size() ? inputs[slot] : 0; });
}
std::vector<uint32_t> emit_spirv_resolving_inputs(SpirvCompute& b, const Block& block,
                                                  const SpirvInputResolver& read_input) {
    if (block.input_count() && !read_input) {
        std::fprintf(stderr, "[ir] input resolver missing\n");
        std::abort();
    }
    return emit_block(b, block, read_input);
}

} // namespace prosper::gpu::ir
