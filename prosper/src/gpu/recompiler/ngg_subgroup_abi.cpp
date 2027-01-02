// ngg_subgroup_abi.cpp -- see ngg_subgroup_abi.hpp.
#include "gpu/recompiler/ngg_subgroup_abi.hpp"

#include "gpu/recompiler/ngg_launch_vgprs.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_recompile_shared.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace prosper::gpu {
namespace {

constexpr int kVcc = 106;
constexpr int kM0 = 124;
constexpr int kExecLo = 126;
constexpr int kExecHi = 127;
constexpr uint32_t kS3GsWaveId = 0x00ff0000u;
// The s2 fields the shell supplies (ngg_subgroup_plan.hpp, ngg_group_info): the subgroup's ES
// vertex count [20:12] and primitive count [30:22]. Every other bit is launched as 0 and a read
// that can observe one is refused.
constexpr uint32_t kS2Supplied = 0x7fdff000u;

// The three launch VGPRs the shell does not supply: v4 (adjacency offsets 4/5) and v6/v7 (ES user
// VGPRs). Bit k of a mask names kTrackedVgpr[k].
constexpr int kTrackedVgpr[3] = {4, 6, 7};
uint8_t tracked_bit(int reg) {
    for (int k = 0; k < 3; ++k)
        if (kTrackedVgpr[k] == reg) return static_cast<uint8_t>(1u << k);
    return 0;
}

int tracked_index(int reg) {
    for (int k = 0; k < 3; ++k)
        if (kTrackedVgpr[k] == reg) return k;
    return -1;
}

// The emitter's named scalar-slot path supports canonical inline selectors only. Do not apply
// the hardware's modulo selector rule to a different slot name (especially Wave32 lane 32+).
int constant_lane(const Rdna2Inst& in, bool wave32) {
    if (in.fmt != Rdna2Format::VOP3 || (in.opcode != 0x360 && in.opcode != 0x361) ||
        in.has_modifier || in.has_sdwa || in.has_dpp || in.clamp || in.omod || in.vop3p_opsel ||
        in.vop3p_opsel_hi || in.vop3p_neg_hi)
        return -1;
    for (uint32_t k = 0; k < 3; ++k)
        if (in.src_neg[k] || in.src_abs[k]) return -1;
    return in.src[1].kind == OperandKind::InlineInt && in.src[1].value >= 0 &&
                   in.src[1].value < (wave32 ? 32 : 64)
               ? in.src[1].value
               : -1;
}

struct State {
    std::bitset<128> sdef;   // scalar registers written on EVERY path (launch values included)
    std::bitset<128> swritten;   // MAY: scalar registers written on some path
    bool s3_overwritten = false;   // s3 no longer holds the launch value on every path
    bool s2_overwritten = false;   // the same for s2
    bool exec_full = false;   // EXEC is all-ones on every path
    uint8_t vall = 0;   // tracked VGPRs written for all 64 lanes on every path
    uint8_t vcur = 0;   // tracked VGPRs written for every lane active in the current EXEC
    // MAY: tracked VGPRs written on some path, in whatever lanes. A path without the write is often
    // one that branched past it because no lane was on.
    uint8_t written = 0;
    std::array<uint64_t, 3> lane_slots{};   // named peers written on EVERY reaching path
    // MAY: a named-slot lifetime occurred without a later all-lane ordinary overwrite. This
    // prevents partial ordinary writes from laundering an unwritten peer into the new route.
    uint8_t named_lifetime = 0;
    bool scc = false;   // SCC written on every path
    // Saved copies of EXEC (#3135): each slot's SGPR pair holds the EXEC of some earlier point on
    // every path (s_mov_b64 sP, exec or a SAVEEXEC), with `vcur` the tracked VGPRs written for
    // every lane of that EXEC. `exec_equal`: EXEC has not been written since, so a VGPR written now
    // covers that saved EXEC too. Restoring EXEC from a pair (s_mov_b64 exec, sP) brings back
    // exactly those lanes, and with them the slot's vcur -- the compiler's if/else idiom. Several
    // slots, because the idiom nests: Kena's 11562c72 saves the loop EXEC into s[4:5] and the inner
    // EXEC into s[6:7], restores s[6:7] inside the loop and s[4:5] before the back edge.
    struct SavedExec {
        int pair = -1;
        uint8_t vcur = 0;
        bool exec_equal = false;
        bool operator==(const SavedExec&) const = default;
    };
    std::array<SavedExec, 4> saved{};
    SavedExec* saved_slot(int pair) {
        for (SavedExec& slot : saved)
            if (slot.pair == pair) return &slot;
        return nullptr;
    }
    void meet(const State& o) {
        sdef &= o.sdef;
        swritten |= o.swritten;
        scc = scc && o.scc;
        s3_overwritten = s3_overwritten && o.s3_overwritten;
        s2_overwritten = s2_overwritten && o.s2_overwritten;
        exec_full = exec_full && o.exec_full;
        vall &= o.vall;
        vcur &= o.vcur;
        written |= o.written;
        for (size_t k = 0; k < lane_slots.size(); ++k) lane_slots[k] &= o.lane_slots[k];
        named_lifetime |= o.named_lifetime;
        // A pair saved on both paths keeps the definitions both paths had; any other is dropped.
        for (SavedExec& slot : saved) {
            if (slot.pair < 0) continue;
            const auto other =
                std::find_if(o.saved.begin(), o.saved.end(),
                             [&](const SavedExec& x) { return x.pair == slot.pair; });
            if (other == o.saved.end()) {
                slot = SavedExec{};
                continue;
            }
            slot.vcur &= other->vcur;
            slot.exec_equal = slot.exec_equal && other->exec_equal;
        }
    }
    bool operator==(const State& o) const {
        return sdef == o.sdef && swritten == o.swritten && s3_overwritten == o.s3_overwritten &&
               s2_overwritten == o.s2_overwritten && exec_full == o.exec_full && vall == o.vall &&
               vcur == o.vcur && written == o.written && lane_slots == o.lane_slots &&
               named_lifetime == o.named_lifetime && scc == o.scc && saved == o.saved;
    }
};

bool constant_operand(const Rdna2Inst& in, const Operand& op, uint32_t& value) {
    if (op.kind == OperandKind::InlineInt) {
        value = static_cast<uint32_t>(op.value);
        return true;
    }
    if (op.kind == OperandKind::Literal) {
        value = in.literal;
        return true;
    }
    return false;
}

uint32_t field_mask(uint32_t offset, uint32_t width) {
    if (width == 0 || offset >= 32) return 0;
    if (width >= 32 - offset) return 0xffffffffu << offset;
    return ((1u << width) - 1u) << offset;
}

uint32_t sdwa_select_mask(uint8_t select) {
    if (select <= 3) return 0xffu << (8u * select);
    if (select == 4) return 0xffffu;
    if (select == 5) return 0xffff0000u;
    return 0xffffffffu;
}

// Which bits of the 32-bit scalar operand `index` the instruction can observe. Only a few exact
// shapes narrow it; everything else demands the whole register. Used for s2 and s3, whose
// unsupplied fields (s2 outside [20:12]/[30:22], s3[23:16]) the shell
// does not supply.
uint32_t demanded_bits(const Rdna2Inst& in, uint32_t index) {
    uint32_t c = 0;
    if (in.fmt == Rdna2Format::SOP2 && index == 0 && constant_operand(in, in.src[1], c)) {
        switch (in.opcode) {
            case 0x1e: return 0xffffffffu >> (c & 31u);   // s_lshl_b32
            case 0x20: return 0xffffffffu << (c & 31u);   // s_lshr_b32
            case 0x27:
            case 0x28: return field_mask(c & 31u, (c >> 16) & 0x7fu);   // s_bfe_[ui]32
            case 0x0e: return c;   // s_and_b32
            default: break;
        }
    }
    if (in.fmt == Rdna2Format::SOP2 && in.opcode == 0x0e && index == 1 &&
        constant_operand(in, in.src[0], c))
        return c;
    // A shift reads five bits of its amount, six for a 64-bit value.
    if (in.fmt == Rdna2Format::SOP2 && index == 1 && in.opcode >= 0x1e && in.opcode <= 0x23)
        return in.opcode & 1u ? 0x3fu : 0x1fu;
    // s_bfm_b32 / s_bfm_b64 read only the low 5 / 6 bits of each source (the field width and
    // offset). The ES prolog's `s_bfm_b64 exec, s3, 0` takes the wave's ES thread count from s3[5:0]
    // (#4808, The Pathless).
    if (in.fmt == Rdna2Format::SOP2 && (in.opcode == 0x24 || in.opcode == 0x25) && index <= 1)
        return in.opcode == 0x24 ? 0x1fu : 0x3fu;
    // s_bitcmp0_b32 / s_bitcmp1_b32 with a constant bit index observe that one bit of S0; the same
    // prolog's `s_bitcmp1_b32 s3, 6` asks whether the count is 64.
    if (in.fmt == Rdna2Format::SOPC && (in.opcode == 0x0c || in.opcode == 0x0d) && index == 0 &&
        constant_operand(in, in.src[1], c))
        return 1u << (c & 31u);
    if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x148 && index == 0) {   // v_bfe_u32
        uint32_t offset = 0, width = 0;
        if (constant_operand(in, in.src[1], offset) && constant_operand(in, in.src[2], width))
            return field_mask(offset & 31u, width & 31u);
    }
    if (in.has_sdwa && (in.fmt == Rdna2Format::VOP1 || in.fmt == Rdna2Format::VOP2 ||
                        in.fmt == Rdna2Format::VOPC)) {
        if (index == 0) return sdwa_select_mask(in.sdwa_src0_sel);
        if (index == 1) return sdwa_select_mask(in.sdwa_src1_sel);
    }
    return 0xffffffffu;
}

bool vector_format(Rdna2Format fmt) {
    switch (fmt) {
        case Rdna2Format::VOP1:
        case Rdna2Format::VOP2:
        case Rdna2Format::VOP3:
        case Rdna2Format::VOP3P:
        case Rdna2Format::VOPC:
        case Rdna2Format::DS:
        case Rdna2Format::MUBUF:
        case Rdna2Format::MTBUF:
        case Rdna2Format::MIMG:
        case Rdna2Format::FLAT:
        case Rdna2Format::EXP:
        case Rdna2Format::VINTRP: return true;
        default: return false;
    }
}

// Data dwords one DS DATA field carries. Unknown opcodes take the widest packet (fail-closed for
// the read inventory, which may only over-report).
uint32_t ds_data_dwords(uint32_t opcode) {
    if (opcode == 0x35 || (opcode >= 0x36 && opcode <= 0x3f) ||
        (opcode >= 0x76 && opcode <= 0x78) || (opcode >= 0xa2 && opcode <= 0xa7) ||
        opcode == 0xb1 || opcode == 0xfe || opcode == 0xff)
        return 0;   // loads, swizzle (source is ADDR), append/consume/ordered count
    if (opcode <= 0x34 || opcode == 0xa0 || opcode == 0xa1 || (opcode >= 0xb0 && opcode <= 0xb3))
        return 1;
    if (opcode >= 0x40 && opcode <= 0x6f) return 2;
    if (opcode == 0xde) return 3;
    return 4;
}

// Full-dword VGPR results of a DS load, by opcode. Partial (D16) loads and anything not listed write
// no definite value.
uint32_t ds_full_result_dwords(uint32_t opcode) {
    switch (opcode) {
        case 0x35:
        case 0x36:
        case 0x39:
        case 0x3a:
        case 0x3b:
        case 0x3c:
        case 0xb1:
        case 0xb2:
        case 0xb3: return 1;
        case 0x37:
        case 0x38:
        case 0x76: return 2;
        case 0xfe: return 3;
        case 0x77:
        case 0x78:
        case 0xff: return 4;
        default: return opcode >= 0x20 && opcode <= 0x34 ? 1u : 0u;   // 32-bit returning atomics
    }
}

bool vop_rmw_destination(const Rdna2Inst& in) {
    // Operations that read their own destination: MAC/FMAC/DOT accumulators, lane writes, permlane
    // (preserves out-of-row lanes), swaps, 16-bit results (the other half), DPP (masked rows/banks
    // keep the old value), SDWA with a partial destination and VOP3 results selecting the high
    // half (OPSEL[3]). The opcode facts are the effects table's (v_fma_mixlo/mixhi_f16 keep the
    // other half).
    if (in.has_dpp) return true;
    if (in.has_sdwa && (in.sdwa_dst_sel != 6 || in.sdwa_dst_unused == 2)) return true;
    if (in.fmt == Rdna2Format::VOP3 && (in.vop3p_opsel & 0x8u)) return true;
    const Rdna2InstructionEffects& effects = rdna2_instruction_effects(in);
    if (!effects.describes_vector_result()) return true;   // fail closed: charge the read
    if (effects.lane_flow == Rdna2LaneFlow::CrossLane || effects.lane_flow == Rdna2LaneFlow::Swap ||
        effects.writes_src0)
        return true;
    // A 16-bit result through the zero-filling SDWA DWORD + UNUSED_PAD form defines the word.
    if (effects.vdst_half && !effects.accumulates && in.has_sdwa) return false;
    return rdna2_valu_result_keeps_old_vdst(in.fmt, in.opcode) == Rdna2Answer::Yes;
}

// Number of VGPRs a vector source names; 0 means "not classified", and the caller refuses the
// program. DS DATA fields are counted by opcode; every VALU width is the effects table's (ISA 70648
// 12.7-12.12, every F64/B64 operand a pair). An encoding the table does not describe stays
// unclassified. This used to be a hand list that missed v_ashrrev_i64's pair and classified the
// VOP3-only space by opcode band.
uint32_t vgpr_source_span(const Rdna2Inst& in, uint32_t index) {
    if (in.fmt == Rdna2Format::DS) return index == 0 ? 1u : ds_data_dwords(in.opcode);
    if (!rdna2_instruction_effects(in).describes_sources()) return 0;
    const uint32_t span = rdna2_valu_vgpr_source_span(in, index);
    return span ? span : 1u;
}

// Definite full-dword VGPR results for the lanes in EXEC (under-reporting is the safe direction).
uint32_t definite_vgpr_results(const Rdna2Inst& in) {
    if (in.dst.kind != OperandKind::VGPR || in.dst.value < 0) return 0;
    switch (in.fmt) {
        case Rdna2Format::VOP1:
        case Rdna2Format::VOP2:
        case Rdna2Format::VOP3:
        case Rdna2Format::VOP3P:
            // Partial results: DPP (masked rows/banks keep the old value), SDWA sub-dword or
            // preserving destinations, single-lane/permuted lane writes, M0-relative
            // destinations and f16 high-half results. Every other VALU result writes all of VDST
            // in each EXEC lane; the part an accumulator or a 16-bit result keeps is charged as a
            // read by vop_rmw_destination, so the word is definite once that read is.
            if (in.has_dpp || (in.has_sdwa && (in.sdwa_dst_sel != 6 || in.sdwa_dst_unused == 2)) ||
                (in.fmt == Rdna2Format::VOP3 && (in.vop3p_opsel & 0x8u)))
                return 0;
            {
                const Rdna2InstructionEffects& effects = rdna2_instruction_effects(in);
                if (!effects.describes_vector_result()) return 0;
                if (effects.lane_flow != Rdna2LaneFlow::LaneWise &&
                    effects.lane_flow != Rdna2LaneFlow::LaneIndex &&
                    effects.lane_flow != Rdna2LaneFlow::Swap)
                    return 0;
                return effects.vdst_dwords;
            }
        case Rdna2Format::DS: return ds_full_result_dwords(in.opcode);
        case Rdna2Format::MUBUF:
            if (in.mubuf_lds || in.opcode > 0x0f || (in.opcode > 0x03 && in.opcode < 0x08))
                return 0;
            return rdna2_vgpr_write_count(in);
        case Rdna2Format::MTBUF: return in.opcode <= 0x03 ? rdna2_vgpr_write_count(in) : 0u;
        case Rdna2Format::MIMG:
            return in.mimg_d16 || rdna2_instruction_may_write_memory(in)
                       ? 0u
                       : rdna2_vgpr_write_count(in);
        default: return 0;
    }
}

enum class ExecEffect : uint8_t { None, Full, Narrow, Other };

ExecEffect exec_effect(const Rdna2Inst& in, bool wave32, bool& writes_lo, bool& writes_hi) {
    writes_lo = writes_hi = false;
    for_each_scalar_write(in, [&](int base, uint32_t width) {
        for (uint32_t w = 0; w < width; ++w) {
            writes_lo |= base + static_cast<int>(w) == kExecLo;
            writes_hi |= base + static_cast<int>(w) == kExecHi;
        }
    });
    const bool cmpx = (in.fmt == Rdna2Format::VOPC || in.fmt == Rdna2Format::VOP3) &&
                      in.opcode < 0x100 && vopc_is_cmpx(in.opcode);
    const bool saveexec = in.fmt == Rdna2Format::SOP1 && sop1_opcode_writes_exec_b64(in.opcode);
    if (cmpx || saveexec) writes_lo = writes_hi = true;
    if (!writes_lo && !writes_hi && !rdna2_instruction_may_change_exec(in)) return ExecEffect::None;
    if (exec_write_sets_full_mask(in)) return ExecEffect::Full;
    // A Wave32 wave's EXEC is EXEC_LO alone, so s_mov_b32 exec_lo, -1 enables every lane.
    if (wave32 && in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB32 && in.n_src == 1 &&
        (in.dst.kind == OperandKind::SGPR || in.dst.kind == OperandKind::Special) &&
        in.dst.value == kExecLo && in.src[0].kind == OperandKind::InlineInt &&
        in.src[0].value == -1)
        return ExecEffect::Full;
    const auto is_exec = [](const Operand& op) {
        return (op.kind == OperandKind::SGPR || op.kind == OperandKind::Special) &&
               op.value == kExecLo;
    };
    if (cmpx) return ExecEffect::Narrow;
    if (in.fmt == Rdna2Format::SOP1 &&
        (in.opcode == kSop1OpcodeAndSaveexecB64 || in.opcode == kSop1OpcodeAndn1SaveexecB64 ||
         in.opcode == kSop1OpcodeAndn1WrexecB64))
        return ExecEffect::Narrow;
    if (in.fmt == Rdna2Format::SOP2 && writes_lo && writes_hi &&
        ((in.opcode == kSop2OpcodeAndB64 && (is_exec(in.src[0]) || is_exec(in.src[1]))) ||
         (in.opcode == 0x15 && is_exec(in.src[0]))))   // s_andn2_b64 exec, exec, x
        return ExecEffect::Narrow;
    return ExecEffect::Other;
}

struct ScalarRead {
    int reg;
    uint32_t demanded;
};
struct Reads {
    std::vector<ScalarRead> scalar;
    std::vector<int> vgpr;
    bool exec = false;
    bool scc = false;
    bool unclassified = false;   // a vector source whose width this inventory does not know
};

void add_scalar(Reads& reads, const Rdna2Inst& in, const Operand& op, uint32_t words,
                uint32_t index) {
    if (op.kind == OperandKind::Special && (op.value == 251 || op.value == 252)) {
        const int base = op.value == 251 ? kVcc : kExecLo;   // VCCZ / EXECZ
        reads.scalar.push_back({base, 0xffffffffu});
        reads.scalar.push_back({base + 1, 0xffffffffu});
        return;
    }
    if (op.kind != OperandKind::SGPR && op.kind != OperandKind::Special) return;
    if (op.value < 0 || op.value > kExecHi || op.value == 125) return;   // NULL and beyond
    for (uint32_t w = 0; w < words; ++w) {
        const int reg = op.value + static_cast<int>(w);
        if (reg > kExecHi) break;
        reads.scalar.push_back({reg, w == 0 ? demanded_bits(in, index) : 0xffffffffu});
    }
}

void add_vgpr(Reads& reads, const Operand& op, uint32_t span) {
    if (op.kind != OperandKind::VGPR || op.value < 0) return;
    for (uint32_t w = 0; w < span; ++w) reads.vgpr.push_back(op.value + static_cast<int>(w));
}

// SCC as an input: an operand naming SCC (253), or an implicit read (s_cbranch_scc0/1, s_addc/
// s_subb, s_cselect, s_cmov, s_cmovk -- the instruction-effects table). An opcode the table cannot
// classify counts as a reader, which only refuses more programs.
bool reads_scc(const Rdna2Inst& in) {
    return rdna2_operand_reads_scc(in) ||
           rdna2_reads_scc_implicitly(in.fmt, in.opcode) != Rdna2Answer::No;
}

// SCC as a definite output. Under-reporting a writer only refuses more programs, so an opcode the
// table cannot classify is not a writer.
bool writes_scc(const Rdna2Inst& in) {
    return rdna2_writes_scc(in.fmt, in.opcode) == Rdna2Answer::Yes;
}

Reads instruction_reads(const Rdna2Inst& in, bool wave32) {
    Reads reads;
    // V_READLANE and V_WRITELANE name their lane and ignore EXEC. Nanite's primitive shader reads the
    // vertex number out of lane 0 before it turns on the lanes that export.
    reads.exec = vector_format(in.fmt) &&
                 !(in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x360 || in.opcode == 0x361));
    reads.scc = reads_scc(in);
    switch (in.fmt) {
        case Rdna2Format::SOP1:
        case Rdna2Format::SOP2:
        case Rdna2Format::SOPC:
            for (uint32_t k = 0; k < in.n_src; ++k) {
                const uint32_t words = scalar_alu_source_words(in, k);
                if (words != UINT32_MAX) add_scalar(reads, in, in.src[k], words ? words : 2u, k);
            }
            if (in.fmt == Rdna2Format::SOP1 && sop1_opcode_writes_exec_b64(in.opcode))
                reads.exec = true;
            if (const uint32_t implicit = scalar_implicit_destination_read_width(in))
                add_scalar(reads, in, in.dst, implicit, 3);
            break;
        case Rdna2Format::SOPK:
            if (const uint32_t implicit = scalar_implicit_destination_read_width(in))
                add_scalar(reads, in, in.dst, implicit, 3);
            break;
        case Rdna2Format::SOPP:
            if (in.opcode == 0x08 || in.opcode == 0x09) reads.exec = true;   // EXECZ/NZ
            if (in.opcode == 0x06 || in.opcode == 0x07) {   // VCCZ/NZ
                reads.scalar.push_back({kVcc, 0xffffffffu});
                reads.scalar.push_back({kVcc + 1, 0xffffffffu});
            }
            // s_sendmsghalt / s_ttracedata read M0. GS_ALLOC_REQ's M0 has its own named check.
            if (in.opcode == 0x11 || in.opcode == 0x16) reads.scalar.push_back({kM0, 0xffffffffu});
            break;
        case Rdna2Format::SMEM:
            add_scalar(reads, in, in.src[0], smem_opcode_is_buffer_load(in.opcode) ? 4u : 2u, 0);
            add_scalar(reads, in, in.src[1], 1, 1);
            break;
        case Rdna2Format::VOP1:
        case Rdna2Format::VOP2:
        case Rdna2Format::VOP3:
        case Rdna2Format::VOP3P:
        case Rdna2Format::VOPC: {
            // A VOP3 encoding always carries three source fields; the ones its opcode does not
            // read decode as s0 and must not count as reads (a phantom s0 refuses the program).
            const uint32_t sources =
                in.fmt == Rdna2Format::VOP3 || in.fmt == Rdna2Format::VOP3P
                    ? std::min<uint32_t>(in.n_src, rdna2_valu_source_count(in.fmt, in.opcode))
                    : in.n_src;
            for (uint32_t k = 0; k < sources; ++k) {
                // A lane mask of a Wave32 wave is one word, and that word may be VCC_HI.
                const uint32_t words = scalar_alu_source_words(in, k, wave32 ? 32u : 64u);
                if (words != UINT32_MAX) add_scalar(reads, in, in.src[k], words ? words : 2u, k);
                if (in.src[k].kind != OperandKind::VGPR) continue;
                const uint32_t span = vgpr_source_span(in, k);
                if (!span) reads.unclassified = true;
                add_vgpr(reads, in.src[k], std::max(1u, span));
            }
            // Implicit VCC: VOP2 cndmask and carry-in in every encoding that has no src2 (e32,
            // SDWA, DPP), and v_div_fmas_f32/f64 (the effects table's implicit reads).
            if (rdna2_instruction_effects(in).implicit_reads & kRdna2ImplicitVcc) {
                reads.scalar.push_back({kVcc, 0xffffffffu});
                if (!wave32) reads.scalar.push_back({kVcc + 1, 0xffffffffu});
            }
            // Named WRITELANE replaces one scalar slot without reading the preserved peers.
            // Other RMW forms, including dynamic or noncanonical lane writes, keep their charge.
            if (vop_rmw_destination(in) && !(in.opcode == 0x361 && constant_lane(in, wave32) >= 0))
                add_vgpr(reads, in.dst, std::max(1u, rdna2_vgpr_write_count(in)));
            break;
        }
        case Rdna2Format::DS:
            for (uint32_t k = 0; k < in.n_src; ++k)
                add_vgpr(reads, in.src[k], vgpr_source_span(in, k));
            if (in.opcode == 0x3d || in.opcode == 0x3e || in.opcode == 0x3f || in.opcode == 0xb0 ||
                in.opcode == 0xb1 || (in.opcode >= 0x19 && in.opcode <= 0x1d))
                reads.scalar.push_back({kM0, 0xffffffffu});
            if (in.opcode >= 0xa2 && in.opcode <= 0xa7) add_vgpr(reads, in.dst, 1);   // D16 merge
            break;
        case Rdna2Format::MUBUF:
        case Rdna2Format::MTBUF:
            // VADDR holds one register per enabled OFFEN / IDXEN (the decoder packs them at bits
            // 12 / 13 of `literal`).
            add_vgpr(reads, in.src[0], ((in.literal >> 12) & 1u) + ((in.literal >> 13) & 1u));
            add_scalar(reads, in, in.src[1], 4, 1);
            add_scalar(reads, in, in.src[2], 1, 2);
            if (rdna2_instruction_may_write_memory(in))
                add_vgpr(reads, in.dst, std::max(1u, rdna2_vgpr_destination_span(in)));
            break;
        case Rdna2Format::MIMG:
            // A non-NSA address runs from VADDR for up to 13 dwords depending on the opcode, dim
            // and A16; charge it through v7, the highest launch VGPR this check guards.
            add_vgpr(reads, in.src[0],
                     in.src[0].value >= 0 && in.src[0].value < 7 ? 8u - in.src[0].value : 4u);
            for (uint32_t k = 0; k < in.mimg_nsa && k < 3; ++k)
                for (uint32_t b = 0; b < 4; ++b)
                    reads.vgpr.push_back(static_cast<int>((in.words[2 + k] >> (8 * b)) & 0xffu));
            add_scalar(reads, in, in.src[1], rdna2_mimg_resource_words(in), 1);
            if (const uint32_t sample = rdna2_mimg_sample_opcode(in.opcode);
                sample >= 0x20 && sample <= 0x6f)
                add_scalar(reads, in, in.src[2], 4, 2);
            if (rdna2_instruction_may_write_memory(in) || in.mimg_d16)
                add_vgpr(reads, in.dst, std::max(1u, rdna2_vgpr_destination_span(in)));
            break;
        case Rdna2Format::FLAT:
            add_vgpr(reads, in.src[0], 2);
            add_scalar(reads, in, in.src[1], in.flat_segment == 1 ? 1u : 2u, 1);
            // A load of whole words (0x08 to 0x0f) only writes its data field; the 16-bit forms merge.
            if (in.opcode < 0x08 || in.opcode > 0x0f) add_vgpr(reads, in.dst, 4);
            break;
        case Rdna2Format::EXP:
            for (uint32_t c = 0; c < 4; ++c) {
                if (!(in.exp_en & (1u << c))) continue;
                add_vgpr(reads, in.exp_compr ? in.src[c / 2] : in.src[c], 1);
            }
            break;
        default: break;
    }
    return reads;
}

bool is_exec_operand(const Operand& op) {
    return (op.kind == OperandKind::SGPR || op.kind == OperandKind::Special) && op.value == kExecLo;
}

// The even SGPR pair below EXEC that `op` names, or -1.
int sgpr_pair(const Operand& op) {
    return op.kind == OperandKind::SGPR && op.value >= 0 && op.value + 1 < kVcc &&
                   (op.value & 1) == 0
               ? op.value
               : -1;
}

// Visits every scalar register `in` overwrites. In Wave32 the mask a vector instruction makes is one
// word, whichever instruction it is; a word taken for overwritten would hide a later read of it.
template <typename Visitor>
void for_each_overwritten_sgpr(const Rdna2Inst& in, bool wave32, Visitor&& visit) {
    const bool scalar = in.fmt == Rdna2Format::SOP1 || in.fmt == Rdna2Format::SOP2 ||
                        in.fmt == Rdna2Format::SOPK || in.fmt == Rdna2Format::SMEM;
    for_each_scalar_write(in, [&](int base, uint32_t width) {
        const uint32_t words = wave32 && !scalar ? 1u : width;
        for (uint32_t word = 0; word < words; ++word) visit(base + static_cast<int>(word));
    });
}

void transfer(State& s, const Rdna2Inst& in, bool wave32) {
    if (writes_scc(in)) s.scc = true;
    const int lane = constant_lane(in, wave32);
    const int spill_index = in.opcode == 0x361 && lane >= 0 ? tracked_index(in.dst.value) : -1;
    if (spill_index >= 0) {
        // CONFIDENCE: HIGH -- READLANE/WRITELANE ignore EXEC (AMD RDNA2 ISA 70648), and the
        // compiler stores a canonical spill as a scalar slot, erasing the whole vreg lifetime.
        const uint8_t bit = tracked_bit(in.dst.value);
        s.lane_slots[static_cast<size_t>(spill_index)] |= uint64_t{1} << lane;
        s.named_lifetime |= bit;
        s.vcur &= static_cast<uint8_t>(~bit);
        s.vall &= static_cast<uint8_t>(~bit);
        for (State::SavedExec& slot : s.saved) slot.vcur &= static_cast<uint8_t>(~bit);
    } else {
        const auto retire = [&](int reg) {
            if (const int k = tracked_index(reg); k >= 0) s.lane_slots[static_cast<size_t>(k)] = 0;
        };
        for_each_possible_vector_write(in, 7, retire);
        // The shared storage inventory excludes the additional TFE status result.
        if (const int status = rdna2_tfe_status_vgpr(in); status >= 0) retire(status);
    }
    if (const uint32_t results = definite_vgpr_results(in)) {
        for (uint32_t w = 0; w < results; ++w) {
            const uint8_t bit = tracked_bit(in.dst.value + static_cast<int>(w));
            s.vcur |= bit;
            s.written |= bit;
            if (s.exec_full) {
                s.vall |= bit;
                s.named_lifetime &= static_cast<uint8_t>(~bit);
            }
            for (State::SavedExec& slot : s.saved)
                if (slot.pair >= 0 && slot.exec_equal) slot.vcur |= bit;
        }
    }
    for_each_overwritten_sgpr(in, wave32, [&](int reg) {
        if (reg >= 0 && reg <= kExecHi) s.sdef.set(static_cast<size_t>(reg));
        if (reg == 3) s.s3_overwritten = true;
        if (reg == 2) s.s2_overwritten = true;
        for (State::SavedExec& slot : s.saved)
            if (slot.pair >= 0 && (reg == slot.pair || reg == slot.pair + 1))
                slot = State::SavedExec{};   // the copy is gone
    });
    // A save of EXEC: s_mov_b64 sP, exec (EXEC unchanged), or a SAVEEXEC (sP = the EXEC before
    // the instruction changes it).
    const bool sop1 = in.fmt == Rdna2Format::SOP1;
    const int dst_pair = sgpr_pair(in.dst);
    const bool copy_of_exec = sop1 && in.opcode == kSop1OpcodeMovB64 && is_exec_operand(in.src[0]);
    if (dst_pair >= 0 && (copy_of_exec || (sop1 && sop1_opcode_is_saveexec_b64(in.opcode)))) {
        // The write above already cleared a slot this pair had; take a free one. With every slot
        // in use the oldest record is dropped, which only forgets definitions (conservative).
        State::SavedExec* slot = s.saved_slot(-1);
        if (!slot) {
            std::rotate(s.saved.begin(), s.saved.begin() + 1, s.saved.end());
            slot = &s.saved.back();
        }
        *slot = {dst_pair, s.vcur, copy_of_exec};
    }
    const int restored_pair = sop1 && in.opcode == kSop1OpcodeMovB64 && in.dst.value == kExecLo
                                  ? sgpr_pair(in.src[0])
                                  : -1;
    State::SavedExec* const restore = restored_pair >= 0 ? s.saved_slot(restored_pair) : nullptr;
    // The shared writer inventory names SGPR destinations; the implicit VCC results of an e32
    // compare (encoded as the VCC special operand) and of the e32 carry operations are added here.
    const bool vopc_to_vcc = in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode) &&
                             in.dst.kind == OperandKind::Special && in.dst.value == kVcc;
    const bool carry_to_vcc = in.fmt == Rdna2Format::VOP2 && !in.has_sdwa && !in.has_dpp &&
                              in.opcode >= 0x28 && in.opcode <= 0x2a;
    if (vopc_to_vcc || carry_to_vcc) {
        s.sdef.set(kVcc);
        s.sdef.set(kVcc + 1);
    }
    bool lo = false, hi = false;
    const ExecEffect effect = exec_effect(in, wave32, lo, hi);
    switch (effect) {
        case ExecEffect::None: break;
        case ExecEffect::Full:
            s.exec_full = true;
            s.vcur = s.vall;
            s.sdef.set(kExecLo);
            s.sdef.set(kExecHi);
            break;
        case ExecEffect::Narrow:
            s.exec_full = false;
            s.sdef.set(kExecLo);
            s.sdef.set(kExecHi);
            break;
        case ExecEffect::Other:
            s.exec_full = false;
            s.vcur = s.vall;
            if (lo) s.sdef.set(kExecLo);
            if (hi) s.sdef.set(kExecHi);
            break;
    }
    // Any EXEC change ends "EXEC is the saved copy" -- including the implicit EXEC writes no
    // explicit destination names (the B32 SAVEEXEC/WREXEC family), which leave lo/hi false.
    if (effect != ExecEffect::None)
        for (State::SavedExec& slot : s.saved) slot.exec_equal = false;
    if (restore) {
        s.vcur = s.vall | restore->vcur;
        restore->exec_equal = true;
    }
    s.swritten |= s.sdef;
}

// The launch loads neither VCC nor an SGPR past the 8 system and 32 user ones. One below that may be a
// user SGPR beyond the count the caller supplies, which ngg_program_user_sgprs learns from the refusal.
bool launch_leaves_open(int reg) {
    return (reg >= 40 && reg <= 105) || reg == kVcc || reg == kVcc + 1;
}

const char* sgpr_reason(int reg) {
    if (reg == 0 || reg == 1) return "ngg-abi-read-s0-s1";
    if (reg == 2) return "ngg-abi-read-s2";
    if (reg == 4 || reg == 5) return "ngg-abi-read-s4-s5";
    if (reg == 6 || reg == 7) return "ngg-abi-read-s6-s7";
    if (reg == kVcc || reg == kVcc + 1) return "ngg-abi-read-undefined-vcc";
    if (reg == kM0) return "ngg-abi-read-undefined-m0";
    if (reg >= 108 && reg <= 123) return "ngg-abi-read-ttmp";
    if (reg == kExecLo || reg == kExecHi) return "ngg-abi-exec-read-before-write";
    return "ngg-abi-read-undefined-sgpr";
}

// s_cbranch_cdbgsys (0x17) is left out: no system debugger is ever attached, so it falls through, and
// its target is the debugger's code past the program's end.
bool is_branch(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP &&
           ((in.opcode >= 0x02 && in.opcode <= 0x09 && in.opcode != 0x03) ||
            (in.opcode >= 0x18 && in.opcode <= 0x1a));
}

void refuse(NggSubgroupAbiFacts& facts, const char* reason, uint32_t pc, const char* fmt = nullptr,
            int value = 0) {
    if (!facts.refusal.empty()) return;
    char detail[64] = {};
    if (fmt) std::snprintf(detail, sizeof(detail), fmt, value);
    char text[192];
    std::snprintf(text, sizeof(text), "reason=%s pc=%u%s%s", reason, pc, fmt ? " " : "", detail);
    facts.reason = reason;
    facts.refusal = text;
}

// Nothing reads the SCC that `ins[at]` writes.
bool scc_unread_after(const std::vector<Rdna2Inst>& ins, size_t at) {
    for (size_t i = at + 1; i < ins.size(); ++i) {
        if (ins[i].is_end) return true;
        if (reads_scc(ins[i]) || is_branch(ins[i])) return false;
        if (writes_scc(ins[i])) return true;
    }
    return false;
}

uint32_t observed_through(const std::vector<Rdna2Inst>& ins, size_t at, bool wave32, int depth);

// The bits of scalar register `reg` that the instructions from `from` on can observe before one
// overwrites it. Every bit once the program branches with the register alive.
uint32_t observed_bits(const std::vector<Rdna2Inst>& ins, size_t from, int reg, bool wave32,
                       int depth) {
    uint32_t bits = 0;
    for (size_t i = from; i < ins.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        if (in.is_end) return bits;
        if (is_branch(in)) break;
        for (const ScalarRead& read : instruction_reads(in, wave32).scalar)
            if (read.reg == reg) bits |= read.demanded & observed_through(ins, i, wave32, depth);
        bool overwritten = false;
        for_each_overwritten_sgpr(in, wave32, [&](int written) { overwritten |= written == reg; });
        if (overwritten || bits == 0xffffffffu) return bits;
    }
    return 0xffffffffu;
}

// The bits of its scalar sources that can show in what `ins[at]` computes, given who reads the
// result. Unreal Engine's NGG prologue masks EXEC with `-1 >> -(s3 >> 8)`: the whole s3 is an
// operand, but a 64-bit shift reads six bits of its amount, so only s3[13:8] matters.
uint32_t observed_through(const std::vector<Rdna2Inst>& ins, size_t at, bool wave32, int depth) {
    constexpr uint32_t kAll = 0xffffffffu;
    const Rdna2Inst& in = ins[at];
    uint32_t amount = 0;
    const bool sum = in.fmt == Rdna2Format::SOP2 && in.opcode <= 0x03;   // s_{add,sub}_{u,i}32
    const bool right_shift =
        in.fmt == Rdna2Format::SOP2 && in.opcode == 0x20 && constant_operand(in, in.src[1], amount);
    if (depth == 0 || (!sum && !right_shift) || in.dst.value < 0 || in.dst.value > kVcc + 1 ||
        !scc_unread_after(ins, at))
        return kAll;
    const uint32_t result = observed_bits(ins, at + 1, in.dst.value, wave32, depth - 1);
    if (right_shift) return result << (amount & 31u);
    // A carry only goes up: a sum's bit depends on the bits at and below it.
    return result ? kAll >> std::countl_zero(result) : 0u;
}

}   // namespace

NggSubgroupAbiFacts analyze_ngg_subgroup_abi(const std::vector<Rdna2Inst>& ins,
                                             const NggSubgroupAbiLaunch& launch) {
    NggSubgroupAbiFacts facts;
    if (ins.empty() || !ins.back().is_end) {
        refuse(facts, "ngg-abi-undecoded", ins.empty() ? 0u : ins.back().pc);
        return facts;
    }
    std::unordered_map<uint32_t, size_t> index_of;
    for (size_t i = 0; i < ins.size(); ++i) index_of[ins[i].pc] = i;

    // Instruction-level refusals that need no dataflow.
    std::map<uint32_t, const Rdna2Inst*> exports;   // target -> EXP
    for (const auto& in : ins) {
        if (in.fmt == Rdna2Format::Unknown) {
            refuse(facts, "ngg-abi-undecoded", in.pc);
            return facts;
        }
        if (rdna2_escapes_decoded_effects(in) ||
            rdna2_instruction_effects(in).lane_flow == Rdna2LaneFlow::Relative) {
            refuse(facts, "ngg-abi-control-transfer", in.pc);
            return facts;
        }
        if (is_branch(in) && !index_of.contains(branch_target(in))) {
            refuse(facts, "ngg-abi-cfg-unresolved", in.pc);
            return facts;
        }
        const bool gws_or_ordered = in.fmt == Rdna2Format::DS &&
                                    ((in.opcode >= 0x19 && in.opcode <= 0x1d) || in.opcode == 0x3f);
        if (rdna2_instruction_may_write_memory(in) ||
            (in.fmt == Rdna2Format::DS && (in.ds_gds || gws_or_ordered)) ||
            (in.fmt == Rdna2Format::FLAT && in.flat_segment == 1) ||
            (in.fmt == Rdna2Format::MUBUF && in.mubuf_lds)) {
            refuse(facts, "ngg-side-effect", in.pc);
            return facts;
        }
        if (in.fmt == Rdna2Format::SOPP && (in.opcode == 0x10 || in.opcode == 0x11)) {
            if (in.opcode != 0x10 || in.simm16 != 9) {
                refuse(facts, "ngg-sendmsg-unsupported", in.pc, "simm16=0x%x", in.simm16 & 0xffff);
                return facts;
            }
            facts.alloc_request_pcs.push_back(in.pc);
        }
        if (in.fmt != Rdna2Format::EXP) continue;
        if (in.exp_compr) {
            refuse(facts, "ngg-export-compressed", in.pc);
            return facts;
        }
        const uint32_t target = in.exp_target;
        const bool param = target >= kExpTargetParam0 && target < kExpTargetParam0 + 32u;
        if (target != kExpTargetPrim && (target < kExpTargetPos0 || target > kExpTargetPos3) &&
            !param) {
            refuse(facts, "ngg-export-target-unsupported", in.pc, "target=%d",
                   static_cast<int>(target));
            return facts;
        }
        if (target == kExpTargetPrim && in.exp_en != 1u) {
            refuse(facts, "ngg-export-prim-channels", in.pc, "en=0x%x",
                   static_cast<int>(in.exp_en));
            return facts;
        }
        if (!exports.emplace(target, &in).second) {
            refuse(facts, "ngg-export-duplicate-target", in.pc, "target=%d",
                   static_cast<int>(target));
            return facts;
        }
    }
    // An EXP inside any [target, branch] range of a backward branch can execute more than once.
    for (const auto& in : ins) {
        if (!is_branch(in) || branch_target(in) > in.pc) continue;
        for (const auto& [target, exp] : exports) {
            if (exp->pc >= branch_target(in) && exp->pc <= in.pc) {
                refuse(facts, "ngg-export-in-cycle", exp->pc, "loop-branch=%d",
                       static_cast<int>(in.pc));
                return facts;
            }
        }
    }
    if (!exports.contains(kExpTargetPrim)) {
        refuse(facts, "ngg-export-missing-prim", ins.back().pc);
        return facts;
    }
    if (!exports.contains(kExpTargetPos0)) {
        refuse(facts, "ngg-export-missing-pos0", ins.back().pc);
        return facts;
    }

    // MUST dataflow to a fixpoint (greatest fixpoint: unreached states start at TOP).
    State entry;
    entry.sdef.set(2);
    entry.sdef.set(3);
    for (uint32_t k = 0; k < launch.user_sgprs && 8u + k <= 105u; ++k) entry.sdef.set(8u + k);
    if (launch.user_data_address_known) {
        entry.sdef.set(0);
        entry.sdef.set(1);
    }
    std::vector<State> in_state(ins.size());
    std::vector<bool> reached(ins.size(), false);
    in_state[0] = entry;
    reached[0] = true;
    std::vector<size_t> worklist{0};
    const auto successors = [&](size_t i) {
        std::vector<size_t> next;
        const Rdna2Inst& in = ins[i];
        if (in.is_end) return next;
        if (is_branch(in)) next.push_back(index_of.at(branch_target(in)));
        if (!(in.fmt == Rdna2Format::SOPP && in.opcode == 0x02) && i + 1 < ins.size())
            next.push_back(i + 1);
        return next;
    };
    while (!worklist.empty()) {
        const size_t i = worklist.back();
        worklist.pop_back();
        State out = in_state[i];
        transfer(out, ins[i], launch.wave32);
        for (size_t next : successors(i)) {
            if (!reached[next]) {
                reached[next] = true;
                in_state[next] = out;
                worklist.push_back(next);
                continue;
            }
            State joined = in_state[next];
            joined.meet(out);
            if (!(joined == in_state[next])) {
                in_state[next] = joined;
                worklist.push_back(next);
            }
        }
    }

    NggLaunchVgprs launch_vgprs(ins, launch.wave32,
                                {kTrackedVgpr[0], kTrackedVgpr[1], kTrackedVgpr[2]});
    for (size_t i = 0; i < ins.size(); ++i) {
        if (!reached[i]) continue;
        const Rdna2Inst& in = ins[i];
        const State& s = in_state[i];
        const Reads reads = instruction_reads(in, launch.wave32);
        // A Wave32 wave has no EXEC_HI: its EXEC is defined once EXEC_LO is.
        if (reads.exec && !(s.sdef.test(kExecLo) && (launch.wave32 || s.sdef.test(kExecHi)))) {
            refuse(facts, "ngg-abi-exec-read-before-write", in.pc);
            return facts;
        }
        if (reads.unclassified) {
            refuse(facts, "ngg-abi-unclassified-vector-width", in.pc, "op=0x%x",
                   static_cast<int>(in.opcode));
            return facts;
        }
        if (reads.scc && !s.scc) {
            refuse(facts, "ngg-abi-read-undefined-scc", in.pc);
            return facts;
        }
        for (const ScalarRead& read : reads.scalar) {
            if (read.reg == 2 && !s.s2_overwritten && (read.demanded & ~kS2Supplied) &&
                (read.demanded & observed_through(ins, i, launch.wave32, 4) & ~kS2Supplied)) {
                refuse(facts, "ngg-abi-read-s2", in.pc, "demanded=0x%08x",
                       static_cast<int>(read.demanded));
                return facts;
            }
            if (read.reg == 3 && !s.s3_overwritten && (read.demanded & kS3GsWaveId) &&
                (read.demanded & observed_through(ins, i, launch.wave32, 4) & kS3GsWaveId)) {
                refuse(facts, "ngg-abi-read-s3-gs-wave-id", in.pc, "demanded=0x%08x",
                       static_cast<int>(read.demanded));
                return facts;
            }
            if (!s.sdef.test(static_cast<size_t>(read.reg))) {
                // One path wrote it and another came past the write. The hardware leaves these registers
                // unloaded, so any word is a possible one there: Nanite's primitive shader computes
                // with VCC_HI after the branch that loads it, and drops the result.
                if (s.swritten.test(static_cast<size_t>(read.reg)) &&
                    launch_leaves_open(read.reg)) {
                    facts.unproven_reads.push_back(
                        {in.pc, PlaceholderFile::Scalar, read.reg, MissingReadCause::NeverLoaded});
                    continue;
                }
                refuse(facts, sgpr_reason(read.reg), in.pc, "s%d", read.reg);
                facts.refused_sgpr = read.reg;
                return facts;
            }
        }
        for (int reg : reads.vgpr) {
            const uint8_t bit = tracked_bit(reg);
            bool defined = (s.vcur & bit) != 0;
            if (bit && (s.named_lifetime & bit)) {
                // Existing current-EXEC facts do not establish an inactive peer. Keep legacy
                // no-spill analysis unchanged, but never give a new slot lifetime that authority.
                const bool selected_peer = in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360;
                const bool cross_lane =
                    selected_peer || in.fmt == Rdna2Format::DS || in.has_dpp ||
                    (in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x377 || in.opcode == 0x378));
                if (cross_lane) defined = (s.vall & bit) != 0;
                if (selected_peer && reg == in.src[0].value) {
                    const int lane = constant_lane(in, launch.wave32);
                    const int k = tracked_index(reg);
                    if (lane >= 0 && (s.lane_slots[static_cast<size_t>(k)] & (uint64_t{1} << lane)))
                        defined = true;
                }
            } else if (bit && !defined) {
                defined = launch_vgprs.reads_written(static_cast<uint32_t>(i), reg);
                // Under a full EXEC a lane that no path wrote still reads what the launch left. For
                // v6 and v7 that is a word nobody describes, which a program can only copy along
                // (Super Meat Boy 3D swaps v21 and v23 through v6 that way); v4 is real data.
                if (!defined && (s.written & bit) && (!s.exec_full || reg != 4)) {
                    defined = true;
                    facts.unproven_reads.push_back(
                        {in.pc, PlaceholderFile::Vector, reg, MissingReadCause::LaunchUnsupplied});
                }
            }
            if (bit && !defined) {
                refuse(facts, reg == 4 ? "ngg-abi-read-v4" : "ngg-abi-read-v6-v7", in.pc, "v%d",
                       reg);
                return facts;
            }
        }
        if (in.fmt == Rdna2Format::SOPP && in.opcode == 0x10 && !s.sdef.test(kM0)) {
            refuse(facts, "ngg-sendmsg-m0-unproven", in.pc);
            return facts;
        }
    }
    // A merged NGG program must allocate its outputs; without GS_ALLOC_REQ every block it writes
    // would be invalid at runtime, so refuse it here where the refused-shader index can see it.
    if (facts.alloc_request_pcs.empty()) {
        refuse(facts, "ngg-sendmsg-missing", ins.back().pc);
        return facts;
    }
    // Every M0 writer must be a scalar ALU instruction, so the value GS_ALLOC_REQ sends is wave data
    // and not a lane-local or memory-loaded word.
    {
        for (const auto& in : ins) {
            bool writes_m0 = false;
            for_each_scalar_write(in, [&](int base, uint32_t width) {
                writes_m0 |= base <= kM0 && kM0 < base + static_cast<int>(width);
            });
            if (writes_m0 && in.fmt != Rdna2Format::SOP1 && in.fmt != Rdna2Format::SOP2 &&
                in.fmt != Rdna2Format::SOPK) {
                refuse(facts, "ngg-sendmsg-m0-unproven", in.pc, "writer-fmt=%d",
                       static_cast<int>(in.fmt));
                return facts;
            }
        }
    }

    // The record layout: flags, PRIM, POS0, [POS1..POS3], PARAM targets ascending.
    NggExportRecordLayout& layout = facts.layout;
    uint32_t word = kNggRecordPos0Word + 4u;
    layout.prim_channels = exports.at(kExpTargetPrim)->exp_en;
    layout.pos0_channels = exports.at(kExpTargetPos0)->exp_en;
    for (uint32_t n = 1; n <= 3; ++n) {
        const auto position = exports.find(kExpTargetPos0 + n);
        if (position == exports.end()) continue;
        (n == 1u ? layout.pos1_word : layout.pos23_word.at(n - 2u)) = word;
        (n == 1u ? layout.pos1_channels : layout.pos23_channels.at(n - 2u)) =
            position->second->exp_en;
        word += 4u;
    }
    for (const auto& [target, exp] : exports) {
        if (target < kExpTargetParam0) continue;
        if (layout.param_targets.size() == kNggMaxParamTargets) {
            refuse(facts, "ngg-export-too-many-params", exp->pc);
            return facts;
        }
        if (layout.param_targets.empty()) layout.first_param_word = word;
        layout.param_targets.push_back(target);
        layout.param_channels.push_back(exp->exp_en);
        word += 4u;
    }
    layout.words_per_lane = word;
    return facts;
}

}   // namespace prosper::gpu
