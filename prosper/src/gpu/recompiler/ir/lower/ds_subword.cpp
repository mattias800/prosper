// ds_subword.cpp -- see ds_subword.hpp.
#include "gpu/recompiler/ir/lower/ds_subword.hpp"

#include "gpu/recompiler/ir/lower/ds_address_lowering.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

namespace prosper::gpu::ir {
namespace {

enum class Half : uint8_t { None, Low, High };   // of the VGPR, for a D16 form

struct Subword {
    uint32_t opcode;
    uint32_t bits;
    bool store, sign;
    Half half;
};

constexpr Subword kSubwords[] = {
    {0x1e, 8, true, false, Half::None},   {0x1f, 16, true, false, Half::None},
    {0xa0, 8, true, false, Half::High},   {0xa1, 16, true, false, Half::High},
    {0x39, 8, false, true, Half::None},   {0x3a, 8, false, false, Half::None},
    {0x3b, 16, false, true, Half::None},  {0x3c, 16, false, false, Half::None},
    {0xa2, 8, false, false, Half::Low},   {0xa3, 8, false, false, Half::High},
    {0xa4, 8, false, true, Half::Low},    {0xa5, 8, false, true, Half::High},
    {0xa6, 16, false, false, Half::Low},  {0xa7, 16, false, false, Half::High},
};

const Subword* find(const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::DS || in.ds_gds) return nullptr;
    for (const Subword& row : kSubwords)
        if (row.opcode == in.opcode) return &row;
    return nullptr;
}

}   // namespace

bool ds_is_subword(const Rdna2Inst& in) { return find(in) != nullptr; }

void emit_ds_subword(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok) {
    const Subword& op = *find(in);
    const auto vread = [&](int r) { return read_vector_for_arbitrary_retry(b, rs, in, r, ok); };
    const uint32_t word = lower_ds_byte_address(b, in, vread);
    const uint32_t address = b.ibin(Op_IAdd, vread(in.src[0].value), b.uconst(in.literal));
    const uint32_t byte = b.ibin(Op_BitwiseAnd, address, b.uconst(op.bits == 8 ? 3u : 2u));
    const uint32_t shift = b.ibin(Op_ShiftLeftLogical, byte, b.uconst(3));
    const uint32_t mask = op.bits == 8 ? 0xffu : 0xffffu;
    if (op.store) {
        uint32_t value = vread(in.src[1].value);
        if (!ok) return;
        if (op.half == Half::High) value = b.ibin(Op_ShiftRightLogical, value, b.uconst(16));
        value = b.ibin(Op_BitwiseAnd, value, b.uconst(mask));
        // Lanes that store different values into one byte race on the console too, where one of them
        // wins. Here the bits of both may remain.
        const uint32_t kept = b.iun(
            Op_Not, b.ibin(Op_ShiftLeftLogical, b.uconst(mask), shift));
        b.lds_atomic(Op_AtomicAnd, word, kept, rs.exec_narrowed, rs.exec);
        b.lds_atomic(Op_AtomicOr, word, b.ibin(Op_ShiftLeftLogical, value, shift),
                     rs.exec_narrowed, rs.exec);
        return;
    }
    const uint32_t old = vreg_old(b, rs, in.dst.value);
    if (!ok) return;
    const uint32_t loaded = b.lds_load(word, rs.exec_narrowed, rs.exec, b.uconst(0));
    uint32_t value = op.sign ? b.bfe_s(loaded, shift, b.uconst(op.bits))
                             : b.bfe_u(loaded, shift, b.uconst(op.bits));
    if (op.half != Half::None) {
        const bool high = op.half == Half::High;
        value = b.ibin(Op_BitwiseAnd, value, b.uconst(0xffff));
        if (high) value = b.ibin(Op_ShiftLeftLogical, value, b.uconst(16));
        value = b.ibin(Op_BitwiseOr, value,
                       b.ibin(Op_BitwiseAnd, old, b.uconst(high ? 0xffffu : 0xffff0000u)));
    }
    rs.vreg[in.dst.value] = value;
    predicate_write(b, rs, in.dst.value, old);
}

}   // namespace prosper::gpu::ir
