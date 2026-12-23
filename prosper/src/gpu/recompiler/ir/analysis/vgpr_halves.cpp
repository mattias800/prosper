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

// SDWA SRC_SEL: 0 to 3 are the bytes, 4 and 5 the words. CONFIDENCE: HIGH -- ISA 70648 13.3.8. An
// OP_SEL source is still read whole.
int read_half(const Rdna2Inst& in, uint32_t k) {
    if (!in.has_sdwa || k > 1 || in.fmt == Rdna2Format::VOP3 || in.fmt == Rdna2Format::VOP3P)
        return -1;
    switch (k ? in.sdwa_src1_sel : in.sdwa_src0_sel) {
        case 0:
        case 1:
        case 4: return 0;
        case 2:
        case 3:
        case 5: return 1;
        default: return -1;
    }
}

}   // namespace prosper::gpu::ir::analysis
