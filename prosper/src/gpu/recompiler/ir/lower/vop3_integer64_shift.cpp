// VOP3 64-bit shifts: v_lshlrev_b64, v_lshrrev_b64 and v_ashrrev_i64.
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include <cstdint>
#include "gpu/recompiler/ir/lower/vop3_integer64_shift_lowering.hpp"
#include "gpu/recompiler/ir/lower/vop3_integer64_shift_internal.hpp"
#include "gpu/recompiler/ir/ops/integer64_shifts.hpp"
namespace prosper::gpu::ir {
bool lower_vop3_integer64_shift(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok) {
    Vop3Integer64ShiftLowering lower{b, rs, in, ok, rs.vreg};
    if (in.opcode == kVop3OpcodeLshlrevB64 || in.opcode == kVop3OpcodeLshrrevB64) {
        lower.shift();
        return true;
    }
    if (in.opcode == kVop3OpcodeAshrrevI64) {
        // v_ashrrev_i64: only the canonical form, with an unused SRC2 of zero.
        if (in.has_modifier || in.has_dpp || in.has_sdwa || (in.words[1] & (0x1ffu << 18))) {
            ok = false;
            return true;
        }
        lower.shift();
        return true;
    }
    return false;
}
// The value of a 64-bit source is two words: a register pair, VCC, or a constant the hardware extends
// with its sign. operand_bits decides per word whether prosper holds it; a pair that is a lane mask
// and has no words is refused there.
bool Vop3Integer64ShiftLowering::is_wide_source(const Operand& source) {
    switch (source.kind) {
        case OperandKind::VGPR: return source.value >= 0 && source.value < 255;
        case OperandKind::SGPR: return source.value >= 0 && source.value % 2 == 0;
        case OperandKind::Special: return source.value == 106;   // VCC
        case OperandKind::InlineInt: return true;
        default: return false;
    }
}
uint32_t Vop3Integer64ShiftLowering::wide_word(Operand source, uint32_t half) {
    if (source.kind == OperandKind::InlineInt)
        return b.uconst(
            half && source.value >= 0 ? 0u : static_cast<uint32_t>(half ? -1 : source.value));
    source.value += static_cast<int>(half);
    return val(source);
}
void Vop3Integer64ShiftLowering::shift() {
    // RDNA masks the count to six bits. An integer operation takes no float or output modifiers.
    const uint32_t opsel = (in.words[0] >> 11) & 0xFu;
    if (in.dst.value < 0 || in.dst.value >= 255 || !is_wide_source(in.src[1]) || in.src_abs[0] ||
        in.src_abs[1] || in.src_abs[2] || in.src_neg[0] || in.src_neg[1] || in.src_neg[2] ||
        in.clamp || in.omod || opsel) {
        ok = false;
        return;
    }
    const uint32_t amount = emit_integer64_shift_count(b, [&] { return val(in.src[0]); });
    const auto& def = *find_integer64_shift(in.fmt, in.opcode);
    const uint32_t result = emit_integer64_shift_result(b, def, [&](uint32_t source) {
        return source == 2 ? amount : wide_word(in.src[1], source);
    });
    const int hi_dst = in.dst.value + 1;
    const uint32_t old_hi = vreg_old(b, rs, hi_dst);
    const auto words = emit_integer64_shift_words(b, result);
    vreg[in.dst.value] = words[0];
    vreg[hi_dst] = words[1];
    predicate_write(b, rs, hi_dst, old_hi);
}
} // namespace prosper::gpu::ir
