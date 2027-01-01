// service_recognizers.cpp -- which instruction is a candidate for which dispatcher service.
#include "gpu/recompiler/dispatcher/partial_wave_masks.hpp"
#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/dispatcher/service_recognizers.hpp"

#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_dpp_row_ror8.hpp"
#include "gpu/recompiler/rdna2_dpp_row_shr.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu::dispatcher {

// `safe` branches have already been proven equivalent to straight-line predication by the
// stage-specific analysis (fragment alpha-test wave early-outs, safe EXECZ regions, and the
// bounded NGG terminal export gate).  The compact SSA emitter feeds them to emit_alu, which
// deliberately no-ops the scalar branch while retaining the per-invocation EXEC effect.  Do the
// same in the CFG fallback: treating one as a basic-block terminator makes a kill-mask SCC look
// like an ordinary scalar boolean, even though the mask lowering intentionally poisons that
// cross-lane SCC.  Astro Bot's complex material PS combines both shapes and was rejected there.
bool ServiceRecognizers::linearized_branch(const Rdna2Inst& in) const {
    return linearized && in.fmt == Rdna2Format::SOPP && linearized->contains(in.pc);
}

bool ServiceRecognizers::cfg_terminator(const Rdna2Inst& in) const {
    if (in.is_end) return true;
    if (linearized_branch(in) || in.fmt != Rdna2Format::SOPP) return false;
    const bool branch = in.opcode >= 0x02 && in.opcode <= 0x09 && in.opcode != 0x03;
    return branch || in.opcode == 0x12; // s_trap terminates the guest wave
}

// Keep block discovery independent of the mask-domain dataflow.  In particular, a
// physical Wave32 SGPR can hold a mask in one lifetime and ordinary scalar data in another.
// Conservatively split every syntactically eligible zero comparison here, then consult the
// block-entry RegState while emitting it to decide which lifetime is actually live.
int ServiceRecognizers::mask_zero_compare_candidate_source(const Rdna2Inst& in) const {
    if (in.fmt != Rdna2Format::SOPC) return -1;
    auto zero = [](const Operand& o) { return o.kind == OperandKind::InlineInt && o.value == 0; };
    auto possible_mask = [](const Operand& o) {
        return o.kind == OperandKind::SGPR || o.kind == OperandKind::Special;
    };
    // B64 EQ/LG and these B32 unsigned zero comparisons depend only on whether any mask bit is
    // set. In particular, Wave32 code commonly uses `s_cmp_gt_u32 vcc_lo, 0` after VOPC.
    const bool b64_compare = in.opcode == 0x12 || in.opcode == 0x13;
    const bool b32_mask_first = proven_wave32_masks && (in.opcode == 0x06 || in.opcode == 0x07 ||
                                                        in.opcode == 0x08 || in.opcode == 0x0b);
    const bool b32_mask_second = proven_wave32_masks && (in.opcode == 0x06 || in.opcode == 0x07 ||
                                                         in.opcode == 0x09 || in.opcode == 0x0a);
    if (possible_mask(in.src[0]) && zero(in.src[1]) && (b64_compare || b32_mask_first))
        return in.src[0].value;
    if (possible_mask(in.src[1]) && zero(in.src[0]) && (b64_compare || b32_mask_second))
        return in.src[1].value;
    return -1;
}

bool ServiceRecognizers::mask_zero_compare_inverts(const Rdna2Inst& in) const {
    if (in.opcode == 0x12 || in.opcode == 0x06) return true; // EQ mask,0 / 0,mask
    const bool mask_first =
        (in.src[0].kind == OperandKind::SGPR || in.src[0].kind == OperandKind::Special) &&
        mask_zero_compare_candidate_source(in) == in.src[0].value;
    return mask_first ? in.opcode == 0x0b                 // mask <= 0
                      : in.opcode == 0x09;                // 0 >= mask
}

// Syberia's fullscreen compute pass compares EXEC with a mask written by an explicit Wave64
// VOPC destination (`s_cmp_lg_u64 exec,s[16:17]`).  Both values live only in the per-lane Bool
// domain, so their scalar inequality is exactly ANY(EXEC xor saved_mask) over the guest wave.
// Keep this deliberately narrower than a general B64 comparison: one operand must be the
// architectural EXEC pair and the other an ordinary saved-mask SGPR pair whose live RegState
// value is checked while emitting the dispatcher case.
int ServiceRecognizers::exec_saved_mask_compare_source(const Rdna2Inst& in) const {
    if (!b.is_compute || b.wave_size != 64 || in.fmt != Rdna2Format::SOPC ||
        (in.opcode != 0x12 && in.opcode != 0x13))
        return -1;
    auto is_exec = [](const Operand& operand) {
        return (operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special) &&
               operand.value == 126;
    };
    auto saved_mask = [](const Operand& operand) {
        return operand.kind == OperandKind::SGPR && operand.value >= 0 && operand.value <= 105;
    };
    if (is_exec(in.src[0]) && saved_mask(in.src[1])) return in.src[1].value;
    if (saved_mask(in.src[0]) && is_exec(in.src[1])) return in.src[0].value;
    return -1;
}

// Unity fragment programs also compare two ordinary saved B64 mask pairs.  Keep candidate
// discovery syntactic so block splitting does not depend on a path-local register lifetime;
// the MUST dataflow (PcValidity) separately proves that BOTH pairs are masks at the exact compare.
// A numeric pair, an EXEC/VCC special pair, or a path-dependent mask/data join therefore does
// not enter this lowering and falls back to the ordinary scalar emitter (or rejects visibly).
std::array<int, 2> ServiceRecognizers::saved_mask_pair_compare_sources(const Rdna2Inst& in) const {
    if (in.fmt != Rdna2Format::SOPC || (in.opcode != 0x12 && in.opcode != 0x13)) return {-1, -1};
    // VCC is such a pair too in a Wave64 kernel: Resident Evil Village 0x207bf9db00 asks with
    // s_cmp_lg_u64 vcc, s[4:5] whether every lane still active has the first lane's value.
    const auto pair_root = [&](const Operand& source) {
        const bool saved =
            source.kind == OperandKind::SGPR && source.value >= 0 && source.value <= 105;
        const bool vcc = b.is_compute && b.wave_size == 64 && source.kind == OperandKind::Special &&
                         source.value == 106;
        return saved || vcc ? source.value : -1;
    };
    const std::array<int, 2> sources{pair_root(in.src[0]), pair_root(in.src[1])};
    return sources[0] < 0 || sources[1] < 0 ? std::array<int, 2>{-1, -1} : sources;
}

uint32_t saved_pair_mask(const RegState& state, int root) {
    if (root == 106) return state.vcc;
    const auto found = state.sreg_bool.find(root);
    return found == state.sreg_bool.end() ? 0 : found->second;
}

// House of the Dead 2 reduces an unsigned value in place across one architectural DPP row
// immediately after the two saved-mask comparisons. Keep this dispatcher escape hatch
// exact: fragment V_MIN_U32, unbounded ROW_SHR, full-mask/no-modifier DPP16 (proved by the
// decoder's has_dpp contract), and one physical VGPR used as VDST/SRC0/SRC1. The subgroup
// operation itself is emitted in the common phase so lanes taking other CFG cases still
// participate without supplying a false neighbor.
bool ServiceRecognizers::fragment_dpp_min_row_shr(const Rdna2Inst& in) const {
    return b.is_fragment && in.fmt == Rdna2Format::VOP2 && in.opcode == 0x13 && in.has_dpp &&
           !in.dpp_bound_ctrl && in.dpp_ctrl >= 0x111u && in.dpp_ctrl <= 0x11fu &&
           in.dst.kind == OperandKind::VGPR && in.src[0].kind == OperandKind::VGPR &&
           in.src[1].kind == OperandKind::VGPR && in.dst.value == in.src[0].value &&
           in.dst.value == in.src[1].value;
}

// Exact native waves use uniform cases; portable row reductions use tagged common phases.
bool ServiceRecognizers::compute_dpp_row_shr(const Rdna2Inst& in) const {
    return b.is_compute && is_compute_dpp_row_shr(in, b.ngg_workgroup_shell);
}

// GTA V's MOV/MIN/MAX ROW_ROR:8 family has the same synchronization requirement as the add
// ladder: exact native waves can shuffle in the uniform dispatcher case, while portable waves
// publish an event-tagged source through workgroup scratch in the common phase.
bool ServiceRecognizers::compute_dpp_row_ror8(const Rdna2Inst& in) const {
    return b.is_compute && dpp_row_ror8_op(in) != DppRowRor8Op::None;
}

// The row reduction is followed by an identity QUAD_PERM whose partial ROW_MASK selects rows
// 1 and 3. No value crosses lanes: selected EXEC-active lanes add their current VDST/SRC0 to a
// distinct SRC1, while masked rows preserve VDST. Keeping this a dedicated dispatcher case
// avoids granting arbitrary partial DPP masks to the generic ALU emitter.
bool ServiceRecognizers::compute_dpp_add_row_mask(const Rdna2Inst& in) const {
    return b.is_compute && is_vadd_nc_u32_dpp_partial_row(in);
}

int ServiceRecognizers::vopc_mask_zero_compare_source(const Rdna2Inst& in) const {
    return prosper::gpu::vopc_mask_zero_compare_source(in);
}

bool ServiceRecognizers::vopc_mask_zero_compare_inverts(const Rdna2Inst& in) const {
    const bool mask_first = in.src[0].kind != OperandKind::InlineInt;
    return mask_first ? in.opcode == 0xe2 || in.opcode == 0xe3   // mask ==/<= 0
                      : in.opcode == 0xe2 || in.opcode == 0xe6;   // 0 ==/>= mask
}

bool ServiceRecognizers::vopc_compares_two_masks(const Rdna2Inst& in) const {
    // A vote through workgroup memory leaves its answer in VCC only, after a phase of its own.
    return (b.is_fragment ? in.dst.value == 106 : b.is_compute && b.native_subgroup_size) &&
           vopc_mask_zero_compare_source(in) < 0 && b.mask_compare_pcs.contains(in.pc);
}

bool ServiceRecognizers::b64_mask_logical_opcode(const Rdna2Inst& in) const {
    return in.fmt == Rdna2Format::SOP2 &&
           (in.opcode == 0x0f || in.opcode == 0x11 || in.opcode == 0x13 || in.opcode == 0x15 ||
            in.opcode == 0x17 || in.opcode == 0x19 || in.opcode == 0x1b || in.opcode == 0x1d);
}

// GTA V scans one physical dword of a saved Wave64 predicate with V_FFBH_U32. In the portable
// dispatcher the predicate exists only as one Bool per guest lane; no host subgroup-width
// contract exists from which operand_bits could form the complete SGPR word. Split every plain
// SGPR-fed candidate syntactically, then use the path-filtered B64 mask state at emission time to
// select the synchronized scratch phase. Ordinary scalar-data inputs still use emit_alu.
bool ServiceRecognizers::portable_mask_ffbh_candidate(const Rdna2Inst& in) const {
    return b.is_compute && b.wave_size == 64 && !b.native_subgroup_size &&
           in.fmt == Rdna2Format::VOP1 && in.opcode == kVop1OpcodeFfbhU32 &&
           in.src[0].kind == OperandKind::SGPR && !in.has_sdwa && !in.has_dpp;
}

// The same for a half of VCC that a compare left and V_MOV_B32 copies to a register of the lanes
// (Demon's Souls 0x4048a21600: 32 threads vote in a wave of 64, the word is their answer).
bool ServiceRecognizers::portable_vcc_half_move_candidate(const Rdna2Inst& in) const {
    return b.is_compute && !b.is_fragment_packet() && b.has_workgroup_execution() &&
           b.wave_size == 64 && !b.native_subgroup_size && !initial_active &&
           in.fmt == Rdna2Format::VOP1 && in.opcode == 0x01 &&
           in.src[0].kind == OperandKind::Special &&
           (in.src[0].value == 106 || in.src[0].value == 107) && !in.has_sdwa && !in.has_dpp;
}

// A 64-bit vector shift with a scalar pair for its value. Lanes that were never launched are fine: the
// plan takes only masks that compares wrote, which leave those bits clear.
bool ServiceRecognizers::portable_mask_shift_candidate(const Rdna2Inst& in) const {
    const Operand &count = in.src[0], &value = in.src[1];
    return b.is_compute && !b.is_fragment_packet() && b.has_workgroup_execution() &&
           b.wave_size == 64 && !b.native_subgroup_size && b.local_count % 64 != 1 &&
           in.fmt == Rdna2Format::VOP3 && in.opcode >= kVop3OpcodeLshlrevB64 &&
           in.opcode <= kVop3OpcodeAshrrevI64 &&
           ((value.kind == OperandKind::SGPR && value.value % 2 == 0) ||
            (value.kind == OperandKind::Special && value.value == 106)) &&
           (count.kind == OperandKind::VGPR || count.kind == OperandKind::InlineInt) &&
           in.dst.value < 255 && !in.src_abs[0] && !in.src_abs[1] && !in.src_neg[0] &&
           !in.src_neg[1] && !in.clamp && !in.omod && !in.has_dpp && !in.has_sdwa;
}

bool ServiceRecognizers::portable_mask_reduction_candidate(const Rdna2Inst& in) const {
    return b.has_workgroup_execution() && b.wave_size == 64 && !b.native_subgroup_size &&
           !initial_active && mask_counts_exact(b) &&
           (in.src[0].kind == OperandKind::SGPR ||
            (in.src[0].kind == OperandKind::Special &&
             (in.src[0].value == 106 || in.src[0].value == 126))) &&
           in.fmt == Rdna2Format::SOP1 &&
           (in.opcode == kSop1OpcodeBcnt1I32B64 || in.opcode == kSop1OpcodeFf1I32B64) &&
           in.dst.value != 126 && in.dst.value != 127;
}

// Guest quad semantics need explicit logical ownership, not the physical GLCompute flag or
// an assumed relation between host subgroups. Packet preflight owns every one of these slots.
bool ServiceRecognizers::packet_wqm_candidate(const Rdna2Inst& in) const {
    return b.is_fragment_packet() &&
           b.packet_quad_topology == FragmentPacketQuadTopology::ConsecutiveLogicalQuads &&
           b.wave_size == 64 && b.local_count == 64 && !b.native_subgroup_size && !initial_active &&
           in.fmt == Rdna2Format::SOP1 && in.opcode == 0x0a;
}

// Compute on a host without the guest's wave: the other lanes of a quad are known in the common phase
// only. S_WQM of two plain numbers is scalar arithmetic and stays with emit_alu.
bool ServiceRecognizers::portable_wqm_candidate(const Rdna2Inst& in) const {
    return b.is_compute && !b.is_fragment_packet() && b.has_workgroup_execution() &&
           b.wave_size == 64 && !b.native_subgroup_size && !initial_active && b.local_count >= 64 &&
           b.local_count % 64 == 0 && in.fmt == Rdna2Format::SOP1 &&
           in.opcode == kSop1OpcodeWqmB64 && (in.dst.value <= 106 || in.dst.value == 126) &&
           !(wqm_has_numeric_destination(in) && wqm_has_intrinsic_numeric_source(in));
}

int ServiceRecognizers::wave64_mask_reduction_source(const Rdna2Inst& in) const {
    if (!b.is_compute || b.wave_size != 64 || in.fmt != Rdna2Format::SOP1 ||
        (in.opcode != 0x10 && in.opcode != 0x14))
        return -1;
    if (in.src[0].kind == OperandKind::SGPR && in.src[0].value >= 0 && in.src[0].value <= 105)
        return in.src[0].value;
    if (in.src[0].kind == OperandKind::Special && in.src[0].value == 106) return 106;
    // Architectural EXEC is a complete B64 mask source. emit_alu already materializes this
    // reduction from EXEC directly, but the MUST dataflow has to agree, or the result is
    // a scalar the dispatcher erases at the next block entry -- see the note at the
    // exact_mask_reduction use. A native ballot or the common portable event reconstructs
    // every bit of the complete guest wave; a partial launched wave is not admitted here.
    //
    // This covers BOTH opcodes admitted above, not only the population count: 0x10 is
    // s_bcnt1_i32_b64 and 0x14 is s_ff1_i32_b64, and `s_ff1_i32_b64 <- exec` (find-first-set over
    // the active mask) reaches this same return. The committed fixture exercises it at dword 336,
    // immediately before the bcnt at 337, so the wider coverage is tested rather than incidental.
    //
    // CONFIDENCE: HIGH — EXEC as a B64 mask source for these two reductions is architectural
    // (RDNA2 ISA 70648 §5.3/§12.2: both take a 64-bit scalar source, and EXEC is a legal SSRC),
    // and the wave-size guard is the same precondition emit_alu already relies on rather than a
    // new assumption. A narrower native subgroup does not cover the guest wave: only the
    // portable common-phase service may use LDS to cross that host subgroup boundary.
    if (in.src[0].kind == OperandKind::Special && in.src[0].value == 126 &&
        (b.native_subgroup_size == b.wave_size || portable_mask_reduction_candidate(in)))
        return 126;
    return -1;
}

int ServiceRecognizers::wave64_mbcnt_mask_root(const Rdna2Inst& in) const {
    if (!b.is_compute || b.wave_size != 64 || in.fmt != Rdna2Format::VOP3 ||
        (in.opcode != 0x365 && in.opcode != 0x366) || in.src[0].kind != OperandKind::SGPR)
        return -1;
    // LOW names the mask pair's low word. HIGH names its high word, while the Bool-domain
    // value remains keyed by the low word. Architectural EXEC/VCC use Special operands and
    // continue through mbcnt_source_bit without this saved-SGPR lifetime proof.
    const int root = in.opcode == 0x366 ? in.src[0].value - 1 : in.src[0].value;
    return root >= 0 && root <= 105 ? root : -1;
}

}   // namespace prosper::gpu::dispatcher
