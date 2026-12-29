// vgpr_halves.cpp -- see vgpr_halves.hpp.
#include "gpu/recompiler/ir/analysis/vgpr_halves.hpp"

#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

namespace prosper::gpu::ir::analysis {

namespace {

int memory_half(const Rdna2Inst& in, const Rdna2MemoryEffects& row) {
    if (row.access != Rdna2MemoryAccess::Load || row.data_write_dwords > 1 ||
        rdna2_vgpr_write_count(in) > 1 || rdna2_tfe_status_vgpr(in) >= 0)
        return -1;
    if (row.result_half == Rdna2MemoryHalf::Low) return 0;
    return row.result_half == Rdna2MemoryHalf::High ? 1 : -1;
}

// SDWA DST_SEL: 4 is WORD_0, 5 is WORD_1 and 6 the whole dword (ISA 70648 13.3.8).
int alu_half(const Rdna2Inst& in, const Rdna2InstructionEffects& row) {
    if (row.vdst_dwords != 1 || row.accumulates || row.writes_src0 || in.has_dpp ||
        row.m0_relative != Rdna2M0Relative::None || in.dst.kind != OperandKind::VGPR ||
        !vector_write_depends_on_old_word(in, true))
        return -1;
    if (in.has_sdwa) return in.sdwa_dst_sel == 4 ? 0 : in.sdwa_dst_sel == 5 ? 1 : -1;
    if (!row.vdst_half) return -1;
    switch (in.fmt) {
        case Rdna2Format::VOP1:
        case Rdna2Format::VOP2: return 0;
        case Rdna2Format::VOP3: return static_cast<int>(in.words[0] >> 14 & 1u);   // OP_SEL[3]
        case Rdna2Format::VOP3P:
            return in.opcode == 0x21 ? 0 : in.opcode == 0x22 ? 1 : -1;   // v_fma_mixlo/mixhi_f16
        default: return -1;
    }
}

// Whether source `k` is a 16-bit one. CONFIDENCE: HIGH -- ISA 70648 chapter 12; an instruction left
// out is read whole.
bool half_source(const Rdna2Inst& in, uint32_t k) {
    const uint32_t op = in.opcode;
    const auto compare = [&] {
        return (op >= 0x89 && op <= 0x8f) || (op >= 0x99 && op <= 0x9f) ||   // i16, class_f16
               (op >= 0xa9 && op <= 0xae) || (op >= 0xb9 && op <= 0xbe) ||   // u16
               (op >= 0xc8 && op <= 0xcf) || (op >= 0xd8 && op <= 0xdf) ||   // f16
               (op >= 0xe8 && op <= 0xef) || (op >= 0xf8 && op <= 0xff);
    };
    const bool half_result = rdna2_instruction_effects(in).vdst_half;
    switch (in.fmt) {
        case Rdna2Format::VOP1: return k == 0 && (op == 0x0b || (half_result && op != 0x0a));
        case Rdna2Format::VOP2: return k < 2 && half_result;
        case Rdna2Format::VOPC: return k < 2 && compare();
        case Rdna2Format::VOP3:
            if (op < 0x100) return k < 2 && compare();
            // v_cvt_f16_f32 has a dword source and v_interp_p2_f16 a dword among them.
            return op == 0x18b || (half_result && op != 0x18a && op != 0x35a);
        case Rdna2Format::VOP3P: return op <= 0x12;   // the packed ones, not the dots and mixes
        default: return false;
    }
}

}   // namespace

int written_half(const Rdna2Inst& in) {
    const Rdna2InstructionEffects& row = rdna2_instruction_effects(in);
    switch (row.status) {
        case Rdna2EffectsStatus::Valu: return alu_half(in, row);
        case Rdna2EffectsStatus::Memory:
            return row.memory.described ? memory_half(in, row.memory) : -1;
        default: return -1;
    }
}

// SDWA SRC_SEL: 0 to 3 are the bytes, 4 and 5 the words. CONFIDENCE: HIGH -- ISA 70648 13.3.8. The
// instructions of `half_source` name the half with OP_SEL, or read the low one where the encoding
// has no such field.
int read_half(const Rdna2Inst& in, uint32_t k) {
    if (in.has_dpp) return -1;   // a word of another lane
    if (!in.has_sdwa) {
        if (!half_source(in, k)) return -1;
        // Per source: bits 11 to 13 for the first or low result, and for a packed instruction's high
        // result bits 59, 60 and 14.
        const uint32_t low = in.words[0] >> (11 + k) & 1u;
        if (in.fmt == Rdna2Format::VOP3) return static_cast<int>(low);
        if (in.fmt != Rdna2Format::VOP3P) return 0;
        const uint32_t high = k == 2 ? in.words[0] >> 14 & 1u : in.words[1] >> (27 + k) & 1u;
        return low == high ? static_cast<int>(low) : -1;
    }
    if (k > 1 || in.fmt == Rdna2Format::VOP3 || in.fmt == Rdna2Format::VOP3P) return -1;
    switch (k ? in.sdwa_src1_sel : in.sdwa_src0_sel) {
        case 0:
        case 1:
        case 4: return 0;
        case 2:
        case 3:
        case 5: return 1;
        case 6:
            return half_source(in, k) ? 0 : -1;   // a 16-bit operation uses the dword's low half
        default: return -1;
    }
}

}   // namespace prosper::gpu::ir::analysis
