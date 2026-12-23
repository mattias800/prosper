// ir.cpp — opcode facts and Block construction for the recompiler IR.
#include <iterator>
#include "gpu/recompiler/ir/ir.hpp"

#include <cstdio>
#include <cstdlib>

namespace prosper::gpu::ir {

namespace {

constexpr OpcodeInfo kInfo[] = {
    {"input", 0, Type::U32},   // the real type is the Inst's own
    {"const.u32", 0, Type::U32},
    {"const.true", 0, Type::Bool},
    {"const.false", 0, Type::Bool},
    {"iadd", 2, Type::U32},
    {"isub", 2, Type::U32},
    {"imul", 2, Type::U32},
    {"umulhi", 2, Type::U32},
    {"smulhi", 2, Type::U32},
    {"and", 2, Type::U32},
    {"or", 2, Type::U32},
    {"xor", 2, Type::U32},
    {"not", 1, Type::U32},
    {"bitreverse", 1, Type::U32},
    {"shl", 2, Type::U32},
    {"lshr", 2, Type::U32},
    {"ashr", 2, Type::U32},
    {"smin", 2, Type::U32},
    {"smax", 2, Type::U32},
    {"umin", 2, Type::U32},
    {"umax", 2, Type::U32},
    {"bfe.u", 3, Type::U32},
    {"select", 3, Type::U32},
    {"select.bool", 3, Type::Bool},
    {"ieq", 2, Type::Bool},
    {"ine", 2, Type::Bool},
    {"ult", 2, Type::Bool},
    {"ule", 2, Type::Bool},
    {"ugt", 2, Type::Bool},
    {"uge", 2, Type::Bool},
    {"slt", 2, Type::Bool},
    {"sle", 2, Type::Bool},
    {"sgt", 2, Type::Bool},
    {"sge", 2, Type::Bool},
    {"udiv", 2, Type::U32},
    {"f32.add", 2, Type::U32},
    {"f32.sub", 2, Type::U32},
    {"f32.mul", 2, Type::U32},
    {"f32.nmin", 2, Type::U32},
    {"f32.nmax", 2, Type::U32},
    {"f32.min", 2, Type::U32},
    {"f32.max", 2, Type::U32},
    {"f32.add.nocontraction", 2, Type::U32},
    {"f32.mul.nocontraction", 2, Type::U32},
    {"f32.fma", 3, Type::U32},
    {"bool.and", 2, Type::Bool},
    {"bool.or", 2, Type::Bool},
    {"bool.not", 1, Type::Bool},
    {"f32.clamp01", 1, Type::U32},
    {"pack.half.lo", 1, Type::U32},
    {"pack.normalized.field", 1, Type::U32},
    {"pack.unsigned.float", 1, Type::U32},
    {"ffbh.u32", 1, Type::U32},
    {"findumsb.u32", 1, Type::U32},
    {"bitcount", 1, Type::U32},
    {"f32.fract", 1, Type::U32},
    {"f32.trunc", 1, Type::U32},
    {"f32.ceil", 1, Type::U32},
    {"f32.roundeven", 1, Type::U32},
    {"f32.floor", 1, Type::U32},
    {"f32.exp2", 1, Type::U32},
    {"f32.log2", 1, Type::U32},
    {"f32.rcp", 1, Type::U32},
    {"f32.inversesqrt", 1, Type::U32},
    {"f32.sqrt", 1, Type::U32},
    {"f32.sin", 1, Type::U32},
    {"f32.cos", 1, Type::U32},
    {"i32.to.f32", 1, Type::U32},
    {"u32.to.f32", 1, Type::U32},
    {"f32.to.u32.sat", 1, Type::U32},
    {"f32.to.i32.sat", 1, Type::U32},
    {"bfe.s", 3, Type::U32},
    {"unpack.half", 1, Type::U32},
    {"f32.ge", 2, Type::Bool},
    {"f32.abs", 1, Type::U32},
    {"f32.lt", 2, Type::Bool},
    {"f32.unord.ne", 2, Type::Bool},
    {"f32.eq", 2, Type::Bool},
    {"f32.ldexp", 2, Type::U32},
    {"pack.norm16", 1, Type::U32},
    {"normalize.field", 1, Type::U32},
    {"f32.le", 2, Type::Bool},
    {"f32.gt", 2, Type::Bool},
    {"f32.lg", 2, Type::Bool},
    {"f32.unord.lt", 2, Type::Bool},
    {"f32.unord.eq", 2, Type::Bool},
    {"f32.unord.le", 2, Type::Bool},
    {"f32.unord.gt", 2, Type::Bool},
    {"f32.unord.ge", 2, Type::Bool},
    {"pack.u64", 2, Type::U64},
    {"u64.lo", 1, Type::U32},
    {"u64.hi", 1, Type::U32},
    {"u64.eq", 2, Type::Bool},
    {"u64.ne", 2, Type::Bool},
    {"u64.lt", 2, Type::Bool},
    {"u64.le", 2, Type::Bool},
    {"u64.gt", 2, Type::Bool},
    {"u64.ge", 2, Type::Bool},
    {"u64.shl", 2, Type::U64},
    {"u64.lshr", 2, Type::U64},
    {"u64.ashr", 2, Type::U64},
    {"u64.bfe", 3, Type::U64},
    {"f64.lt", 2, Type::Bool},
    {"f64.eq", 2, Type::Bool},
    {"f64.le", 2, Type::Bool},
    {"f64.gt", 2, Type::Bool},
    {"f64.lg", 2, Type::Bool},
    {"f64.ge", 2, Type::Bool},
    {"f64.unord.lt", 2, Type::Bool},
    {"f64.unord.eq", 2, Type::Bool},
    {"f64.unord.le", 2, Type::Bool},
    {"f64.unord.gt", 2, Type::Bool},
    {"f64.unord.ne", 2, Type::Bool},
    {"f64.unord.ge", 2, Type::Bool},
    {"image.pack.half.lo", 1, Type::U32},
    {"image.pack.half2", 2, Type::U32},
    {"format.unpack.half", 1, Type::U32},
    {"lane.id", 0, Type::U32},
    {"shuffle", 2, Type::U32},
    {"quad.broadcast", 1, Type::U32},
    {"quad.broadcast.bool", 1, Type::Bool},
};
static_assert(std::size(kInfo) == static_cast<size_t>(Opcode::QuadBroadcastBool) + 1);

// The type argument `slot` of `op` must have.
Type argument_type(Opcode op, size_t slot) {
    if (op == Opcode::BoolAnd || op == Opcode::BoolOr || op == Opcode::BoolNot ||
        op == Opcode::QuadBroadcastBool)
        return Type::Bool;
    if ((op == Opcode::Select || op == Opcode::BoolSelect) && slot == 0) return Type::Bool;
    if (op == Opcode::BoolSelect) return Type::Bool;
    if (op >= Opcode::U64Shl && op <= Opcode::U64AShr) return slot == 0 ? Type::U64 : Type::U32;
    if (op >= Opcode::U64Lo && op <= Opcode::U64Ge) return Type::U64;
    if (op == Opcode::U64Bfe && slot == 0) return Type::U64;
    if (op >= Opcode::F64Lt && op <= Opcode::F64UnordGe) return Type::U64;   // binary64 words
    return Type::U32;
}

// A malformed Block is a lowering bug, never a property of the guest program, so it stops the
// process loudly instead of producing a module that silently computes something else. No exception:
// recompilation runs inside guest calls (ADR 0022).
[[noreturn]] void malformed(const char* what, const OpcodeInfo& info) {
    std::fprintf(stderr, "[ir] malformed block: %s (%s)\n", what, info.name);
    std::abort();
}

} // namespace

const OpcodeInfo& opcode_info(Opcode op) {
    return kInfo[static_cast<size_t>(op)];
}

Value Block::append(const Inst& inst) {
    const OpcodeInfo& info = opcode_info(inst.op);
    if (inst.op != Opcode::Input && inst.type != info.result)
        malformed("wrong result type", info);
    for (size_t slot = 0; slot < inst.args.size(); ++slot) {
        const Value arg = inst.args[slot];
        if (slot >= info.arity) {
            if (arg.valid()) malformed("extra argument", info);
            continue;
        }
        if (!arg.valid() || arg.index >= insts_.size())
            malformed("undefined argument", info);
        if (insts_[arg.index].type != argument_type(inst.op, slot))
            malformed("argument type mismatch", info);
    }
    if (inst.op == Opcode::Input) {
        if (inst.imm != input_count_) malformed("inputs must be numbered in order", info);
        ++input_count_;
    }
    if ((inst.op == Opcode::UnpackHalf || inst.op == Opcode::FormatUnpackHalf) && inst.imm > 1)
        malformed("half component out of range", info);
    if (inst.op == Opcode::PackNorm16 && inst.imm > 1)
        malformed("normalized-pack mode out of range", info);
    if (inst.op == Opcode::NormalizeField &&
        (!(inst.imm & 0x7fffffffu) || (inst.imm & 0x7fffffffu) >= 0x7f800000u))
        malformed("normalized-field divisor must be finite and positive", info);
    if (inst.op == Opcode::PackNormalizedField &&
        ((inst.imm & ~0x11fu) || (inst.imm & 31u) < 2 || (inst.imm & 31u) > 16))
        malformed("normalized pack width or mode out of range", info);
    if (inst.op == Opcode::PackUnsignedFloat && inst.imm != 5 && inst.imm != 6)
        malformed("unsigned float mantissa out of range", info);
    insts_.push_back(inst);
    return Value{static_cast<uint32_t>(insts_.size() - 1)};
}

} // namespace prosper::gpu::ir
