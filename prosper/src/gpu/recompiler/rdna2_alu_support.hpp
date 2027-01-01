#include <string>
#include <memory>
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#pragma once
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"
#include "gpu/recompiler/rdna2_native_launch.hpp"
#include "gpu/recompiler/rdna2_proved_words.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/recompiler/rdna2_scalar_vcc_retirement.hpp"

// Lifted out of rdna2_to_spirv.cpp's anonymous namespaces so the emit functions that
// operate on them can live in their own translation units. These are INTERNAL to the
// recompiler: nothing outside src/gpu/recompiler/ should include this header.

// rdna2_alu_support.hpp — helpers shared by rdna2_emit_alu.cpp and rdna2_to_spirv.cpp.
// INTERNAL to src/gpu/recompiler/.
#include <atomic>
#include <cstdint>
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/diagnostics/diagnostic_selectors.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_cf9200_contract.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_compute_contracts.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_packed_pointer.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_buffer_shadow.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_pointer_analysis.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <algorithm>
#include <bit>
#include <cstdarg>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu {

// Complete S_MOV_B64-to-EXEC transfer, including owned logical-Wave64 numeric scalar pairs.
bool emit_s_mov_b64_exec(SpirvCompute& b, RegState& rs, const Rdna2Inst& in);
// S_CMOV_B64 into EXEC: EXEC = SCC ? S0 : EXEC, per lane. False (refuse) for a source with no lane
// mask, or no live SCC.
bool emit_s_cmov_b64_exec(SpirvCompute& b, RegState& rs, const Rdna2Inst& in);
// emit_alu's entry for it: true (with `ok` set) when `in` is s_cmov_b64 into EXEC; any other
// instruction, including s_cmov_b64 to another destination, returns false and falls through.
bool emit_exec_cmov(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok);
// S_BFM_B64 of two constants in Wave32, where a lane mask is one word: 64 bits of data and no mask.
inline bool s_bfm_b64_is_a_number(const Rdna2Inst& in, uint32_t wave_size) {
    const auto constant = [](const Operand& source) {
        return source.kind == OperandKind::InlineInt || source.kind == OperandKind::Literal;
    };
    return wave_size == 32 && in.fmt == Rdna2Format::SOP2 && in.opcode == kSop2OpcodeBfmB64 &&
           in.dst.value <= 105 && constant(in.src[0]) && constant(in.src[1]);
}
void record_s_bfm_b64_scalar_data(SpirvCompute& b, RegState& rs, const Rdna2Inst& in,
                                  uint32_t width, uint32_t offset, bool ok);
bool numeric_vcc_move_has_lane_context(const SpirvCompute& b);
uint32_t s_mov_b64_numeric_mask_bit(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in);
void retire_data_only_b64_mask(RegState& rs, int destination);
void retire_scalar_data_word_mask(RegState& rs, int destination);
bool copy_s_mov_b64_scalar_pair(SpirvCompute&, RegState&, const Rdna2Inst&, bool source_mask);
uint32_t packet_and_saveexec_source_mask(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                                         uint32_t fallback);
const char* packet_b64_mask_move_source_gap(const SpirvCompute& b, const Rdna2Inst& in,
                                            const std::set<int>& masks,
                                            const std::set<int>& scalar_words,
                                            const std::set<int>& ambiguous);

// Project a known B64 constant onto this emulated lane; shifts never exceed 31.
inline uint32_t constant_mask_bit(SpirvCompute& b, uint32_t lo, uint32_t hi) {
    if (lo == UINT32_MAX && hi == UINT32_MAX) return b.btrue();
    if (lo == 0 && hi == 0) return b.bfalse();
    // A Vulkan vertex invocation is the single guest lane retained by the NGG approximation. It is
    // lane zero, so an inline B64 mask contributes exactly its low bit; vertex modules do not declare
    // LocalInvocationIndex, and trying to use that compute-only ID emitted invalid SPIR-V ID zero.
    if (b.ngg_one_lane) return (lo & 1u) ? b.btrue() : b.bfalse();
    if (b.is_vertex) return 0; // an ordinary VS has no proven lane identity for a partial wave mask
    const uint32_t lane_id = b.is_fragment ? b.subgroup_local_id() : b.linear_localid;
    const uint32_t lane = b.ibin(Op_BitwiseAnd, lane_id,
                                  b.uconst(b.wave_size - 1));
    const uint32_t bit = b.ibin(Op_BitwiseAnd, lane, b.uconst(31));
    const uint32_t high = b.ucmp(Op_UGreaterThanEqual, lane, b.uconst(32));
    const uint32_t word = b.sel(high, b.uconst(hi), b.uconst(lo));
    return b.ucmp(Op_INotEqual,
        b.ibin(Op_BitwiseAnd, b.ibin(Op_ShiftRightLogical, word, bit), b.uconst(1)),
        b.uconst(0));
}

// CONFIDENCE: HIGH -- inline signed integers extend their sign to B64, while decoded literal
// dwords for b64 operands zero-extend (AMD LLVM Operand Syntax, Integer Value Conversion).
inline uint32_t inline_int_mask_bit(SpirvCompute& b, int value) {
    return constant_mask_bit(b, static_cast<uint32_t>(value), value < 0 ? UINT32_MAX : 0u);
}

// V_MBCNT_HI positions its 32-bit S0 at lanes 32..63 (ISA ops 869/870: HI tests S0 bit i against
// ThreadMask[32+i]) — S0 is an independent 32-bit value, NOT the high dword of a 64-bit-extended
// operand. Lanes < 32 never contribute to the HI window, so their bit is 0.
inline uint32_t inline_int_mask_bit_hi(SpirvCompute& b, int value) {
    if (value == 0) return b.bfalse();
    if (b.ngg_one_lane) return b.bfalse(); // the modeled NGG lane is lane zero, never in the HI window
    if (b.is_vertex) return 0;
    const uint32_t lane_id = b.is_fragment ? b.subgroup_local_id() : b.linear_localid;
    const uint32_t lane = b.ibin(Op_BitwiseAnd, lane_id, b.uconst(b.wave_size - 1));
    const uint32_t high = b.ucmp(Op_UGreaterThanEqual, lane, b.uconst(32));
    const uint32_t bit  = b.ibin(Op_BitwiseAnd, lane, b.uconst(31));   // lane-32 for lanes >= 32
    const uint32_t isset = b.ucmp(Op_INotEqual,
        b.ibin(Op_BitwiseAnd,
               b.ibin(Op_ShiftRightLogical, b.uconst(static_cast<uint32_t>(value)), bit),
               b.uconst(1)),
        b.uconst(0));
    return b.bsel(high, isset, b.bfalse());
}

// These operands are numeric dwords by construction. They never need a peer-lane rendezvous;
// keep the CFG event inventory in agreement with the ALU lowering. SGPRs require a separate
// live-state check because the same physical word may hold a Boolean-domain wave mask.
inline bool mbcnt_has_intrinsic_numeric_source(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::VOP3 &&
        (in.opcode == 0x365 || in.opcode == 0x366) &&
        (in.src[0].kind == OperandKind::InlineInt ||
         in.src[0].kind == OperandKind::InlineFloat ||
         in.src[0].kind == OperandKind::Literal || in.src[0].kind == OperandKind::VGPR);
}

inline bool mbcnt_has_scalar_numeric_source(const RegState& rs, const Operand& source) {
    if (source.kind != OperandKind::SGPR) return false;
    // A scalar phi/placeholder coexisting with a saved mask is not proof of raw numeric bits.
    // Conservatively retain the mask-domain route for either physical half of such a pair.
    if (rs.sreg_bool.contains(source.value) ||
        (source.value > 0 && rs.sreg_bool.contains(source.value - 1)) ||
        rs.sreg_wave64_mask_half.contains(source.value)) return false;
    return rs.sreg.contains(source.value) || rs.sreg_input.contains(source.value);
}

inline bool wqm_has_scalar_numeric_source(const RegState& rs, const Rdna2Inst& in) {
    // Dispatcher scalar variables and descriptor-only loads can contain synthetic placeholders.
    // Neither their presence nor a missing Bool alias proves that these are guest DATA bits.
    if (!rs.scalar_presence_has_no_placeholders ||
        in.src[0].kind != OperandKind::SGPR || in.src[0].value < 0 ||
        in.src[0].value > (in.opcode == 0x0a ? 104 : 105) ||
        (in.opcode == 0x0a && (in.src[0].value & 1))) return false;
    if (rs.sreg_srt.contains(in.src[0].value) ||
        !mbcnt_has_scalar_numeric_source(rs, in.src[0])) return false;
    if (in.opcode == 0x09) return true;
    Operand high = in.src[0];
    ++high.value;
    return !rs.sreg_srt.contains(high.value) && mbcnt_has_scalar_numeric_source(rs, high);
}

// A numeric write replaces physical words, not just a saved predicate's root. End every
// overlapping one-word or two-word mask lifetime, including an odd-rooted B64 high-half alias.
inline void invalidate_wqm_numeric_mask_aliases(RegState& rs, int dst, int width) {
    for (auto it = rs.sreg_bool.begin(); it != rs.sreg_bool.end();) {
        const int root = it->first;
        const int mask_width = rs.sreg_bool_b32.contains(root) ? 1 : 2;
        if (root < dst + width && dst < root + mask_width) {
            rs.sreg_bool_narrowed.erase(root);
            rs.sreg_bool_b32.erase(root);
            it = rs.sreg_bool.erase(it);
        } else ++it;
    }
    for (int word = dst; word < dst + width; ++word) {
        rs.sreg_bool_b32.erase(word);
        rs.sreg_bool_narrowed.erase(word);
        expire_wave64_mask_half(rs, word);
        rs.sreg_srt.erase(word);
    }
}

inline uint32_t numeric_wqm_word(SpirvCompute& b, uint32_t bits) {
    // AMD RDNA2 ISA 70648 section 12.3, ops 9/10: any set bit widens its nibble to 0xf.
    // Reduce each nibble into its low bit, then expand the eight independent bits in parallel.
    uint32_t any = bits;
    for (uint32_t shift = 1; shift < 4; ++shift)
        any = b.ibin(Op_BitwiseOr, any,
                     b.ibin(Op_ShiftRightLogical, bits, b.uconst(shift)));
    return b.ibin(Op_IMul, b.ibin(Op_BitwiseAnd, any, b.uconst(0x11111111u)), b.uconst(15));
}

// Per-invocation bit of a 64-bit mask consumed by V_MBCNT. The HI instruction names the odd SGPR
// of an aligned scalar pair (for example s7 for s[6:7]), while our bool-domain mask is keyed by the
// pair's low register. The LOW instruction names that root directly; the HIGH instruction names the
// following register, so only source-1 can represent its mask bits. An exact HIGH key would instead
// describe source:source+1 and silently read the wrong physical dword. VCC/EXEC are represented
// directly rather than through the scalar-data register file —
// but only in the canonical pairing (LO with the low half, HI with the high half); a cross-pairing
// (e.g. v_mbcnt_lo with exec_hi) reads OTHER lanes' bits, which the per-invocation model cannot
// represent, so it returns the 0 reject sentinel.
inline uint32_t mbcnt_source_bit(SpirvCompute& b, const RegState& rs, const Operand& source,
                          bool high_half) {
    if (source.value == 126 || source.value == 127)
        return (source.value == (high_half ? 127 : 126)) ? rs.exec : 0;
    if (b.wave_size == 32 && source.value == 107) {
        // A Wave32 mask is one word, so VCC_HI holds one of its own, unrelated to VCC_LO (The Blood
        // of Dawnwalker 0x2680195b00: v_cmp_ne_u32_sdwa vcc_hi, 0, v2; v_mbcnt_lo_u32_b32 v0, vcc_hi).
        const auto own = rs.sreg_bool.find(107);
        return high_half || own == rs.sreg_bool.end() ? 0 : own->second;
    }
    if (source.value == 106 || source.value == 107)
        return (source.value == (high_half ? 107 : 106)) ? rs.vcc : 0;
    if (source.kind == OperandKind::InlineInt)
        return high_half ? inline_int_mask_bit_hi(b, source.value)
                         : inline_int_mask_bit(b, source.value);
    if (source.kind != OperandKind::SGPR) return 0;
    const int root = high_half ? source.value - 1 : source.value;
    if (root < 0) return 0;
    const auto found = rs.sreg_bool.find(root);
    return found == rs.sreg_bool.end() ? 0 : found->second;
}

// S_CSELECT_B32 recycling VCC_LO as ordinary scalar scratch. GTA V selects inline constants; the
// stock Unreal volumetric-fog kernel selects tracked SGPRs and then CHAINS through VCC_LO itself
// (#2741: The Plucky Squire 0x3015fd0000 pc217/220/223 is a four-wide cascade -- an SGPR-only
// widening fixes pc217 and re-rejects at pc220, whose second source decodes as Special 106).
//
// This is a SHAPE predicate over operand KINDS only. Whether a non-constant source actually HOLDS
// scalar data is decided elsewhere and deliberately not duplicated here: the whole-stream pre-pass
// answers it with source_is_scalar_word(), and emit_alu's operand_bits() rejects any source whose
// dword is not representable in the per-invocation model. Acceptance additionally requires the
// separate complete_scalar_pair / vcc_b32_low_only_pcs proof at each PC -- whether the untouched
// VCC_HI word may be discarded or must form a complete scalar pair is never a property of the
// select itself.
//
// VCC_HI (Special 107) is deliberately NOT admitted as a source here (its scalar-DATA form has its
// own gate, is_wave64_vcc_lo_cselect_reading_vcc_hi below). Where the low-only proof applies
// it has just declared that word dead, and reading it back as data at native subgroup 64 would
// materialize a ballot half the proof said nobody can observe. Two packet-drift guards in
// test_rdna2_to_spirv.cpp exist to keep that fail-visible, and admitting Special 106..125 wholesale
// breaks both.
inline bool is_wave64_vcc_lo_scalar_cselect(const Rdna2Inst& in) {
    const auto scalar_source_kind = [](const Operand& o) {
        // `Literal` belongs here for the same reason the two Inline kinds do, and it is arguably the
        // strongest member of the set: a literal is a 32-bit constant dword embedded in the
        // instruction stream, so it is uniform across the wave BY CONSTRUCTION -- it cannot carry a
        // per-lane value the way an SGPR at least notionally could. Its absence was an omission
        // rather than a safety property; the paragraph above this function documents why VCC_HI is
        // deliberately excluded and says nothing about literals.
        //
        // Measured on The House of the Dead 2: Remake (#1907), whose Training 1 world renders black:
        // TWO full-resolution screen-space compute passes (240x135 groups of 8x8 = 1920x1080) are
        // declined ~2,600 times each, and both decline on the byte-identical instruction
        // `856aff6a 00000000` -- `s_cselect_b32 vcc_lo, vcc_lo, <literal>`. src[0] is VCC_LO and was
        // already admitted; src[1] is the literal and was not, so the pair failed to classify as a
        // B32 VCC scalar write and the whole program fell out.
        return o.kind == OperandKind::InlineInt || o.kind == OperandKind::InlineFloat ||
               o.kind == OperandKind::Literal ||
               o.kind == OperandKind::SGPR ||
               (o.kind == OperandKind::Special && o.value == 106);
    };
    return in.fmt == Rdna2Format::SOP2 && in.opcode == kSop2OpcodeCselectB32 &&
        in.dst.kind == OperandKind::SGPR && in.dst.value == 106 &&
        scalar_source_kind(in.src[0]) && scalar_source_kind(in.src[1]);
}

// The one VCC_HI form the predicate above leaves out: a Wave64 `s_cselect_b32 vcc_lo, a, b` where
// at least one source is VCC_HI and the other is a kind that predicate admits. The exclusion above
// is about a VCC_HI that holds a MASK half; this shape is only the operand pattern, and emit_alu
// admits it solely when VCC_HI already holds a scalar DATA dword and the pair is a complete scalar
// pair at that PC -- so the read returns the tracked dword and no ballot is materialized.
//
// Seen live (#4808): Wave64 compute programs in PPSA28000 and PPSA29343 build a 64-bit select in
// the VCC pair as `s_cselect_b32 vcc_hi, 1, 0; ...; s_cselect_b32 vcc_lo, 1, vcc_hi` and move
// both halves to VGPRs as data; PPSA05325 selects `s_cselect_b32 vcc_lo, vcc_lo, vcc_hi`.
// CONFIDENCE: HIGH (S_CSELECT_B32 is a plain dword select on SCC, RDNA2 ISA 70648 SOP2).
inline bool is_wave64_vcc_lo_cselect_reading_vcc_hi(const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::SOP2 || in.opcode != kSop2OpcodeCselectB32 ||
        in.dst.kind != OperandKind::SGPR || in.dst.value != 106)
        return false;
    const auto is_vcc_hi = [](const Operand& o) {
        return o.kind == OperandKind::Special && o.value == 107;
    };
    if (!is_vcc_hi(in.src[0]) && !is_vcc_hi(in.src[1])) return false;
    // Substitute an admitted kind for each VCC_HI source and reuse the base predicate, so the two
    // can never disagree about any other operand.
    Rdna2Inst probe = in;
    for (Operand& source : probe.src)
        if (is_vcc_hi(source)) source = Operand{OperandKind::InlineInt, 0};
    return is_wave64_vcc_lo_scalar_cselect(probe);
}

// IMAGE_GET_LOD currently models only the ordinary FP32 sampled-image form. Keep the unsupported
// Table 100 control families separate so each can be mutation-tested, while production and the
// table-less coverage classifier consume one shared predicate and cannot drift apart.
// NSA is modelled in exactly one shape: [u, v] as VADDR plus byte 0 of one extra dword, every
// other byte zero (House of the Dead 2, #4808). Any further NSA address is an operand this form
// does not have.
inline bool mimg_get_lod_nsa_two_addresses(const Rdna2Inst& in) {
    return in.mimg_nsa != 0u && in.len_dwords == 3u && (in.words[2] & 0xffffff00u) == 0u;
}
inline bool mimg_get_lod_has_address_controls(const Rdna2Inst& in) {
    return (in.mimg_nsa != 0u && !mimg_get_lod_nsa_two_addresses(in)) || in.mimg_unorm ||
           in.mimg_a16;
}
inline bool mimg_get_lod_has_cache_controls(const Rdna2Inst& in) {
    return in.mimg_dlc || in.mimg_glc || in.mimg_slc;
}
inline bool mimg_get_lod_has_result_controls(const Rdna2Inst& in) {
    return in.mimg_r128 || in.mimg_tfe || in.mimg_lwe || in.mimg_d16;
}
inline bool mimg_get_lod_has_unmodeled_controls(const Rdna2Inst& in) {
    return mimg_get_lod_has_address_controls(in) ||
           mimg_get_lod_has_cache_controls(in) ||
           mimg_get_lod_has_result_controls(in) ||
           in.mimg_reserved;
}

// IMAGE_GET_LOD (0x60), fragment 2D only; false refuses (rdna2_emit_image_lod.cpp).
bool emit_image_get_lod(SpirvCompute& b, RegState& rs, const Rdna2Inst& in,
                        const ShaderResource& res, bool uint_texture);

// image_sample_c = 0x28 (implicit-LOD depth compare, vaddr [dref, u, v]) and
// image_sample_o = 0x30 (implicit-LOD sample with the packed texel offset first,
// [offset, u, v]); llvm-mc gfx1030 on live NSA bytes: Yakuza Kiwami
// `image_sample_c v0, [v14, v7, v12], s[16:23], s[0:3] dmask:0x1 dim:2D` and Bendy and
// the Ink Machine `image_sample_o v[19:21], [v5, v25, v26], ... dmask:0x7 dim:2D` (#4808).
// Both are lowered only where the implicit LOD cannot change the answer: a T# with ONE
// mip level, so no level is selected and an offset folded at level 0's size is exact.
// For _c the existing manual comparison (the _c_lz lowering) also needs equal min and
// mag filters (the LOD sign picks between them) and no anisotropy (it takes no
// derivatives). Every other resource stays refused. CONFIDENCE: HIGH on the operand
// order (ISA 8.2.5 "{offset}{bias}{z-compare}{derivative}{body}", as _c_lz and _lz_o
// already read it); HIGH on the single-level equivalence.
inline bool mimg_single_level_implicit_form(const Rdna2Inst& in, const ShaderResource& res) {
    if (in.mimg_dim != 1u || res.declared_mip_levels != 1u) return false;
    if (rdna2_mimg_sample_opcode(in.opcode) == 0x30) return true;
    // One level is not a fact about a texture heap: its stand-in describes none of the elements.
    return in.opcode == 0x28 && !res.heap_records && res.min_filter == res.mag_filter &&
           !res.max_aniso_ratio;
}

// Resolve an operand to its raw 32-bit value (bits). Float ops bitcast these to float.
// `ok`: cleared when the operand's VALUE is not representable — a Special operand read as ALU DATA
// (VCC/EXEC live as per-lane bools in rs.vcc/rs.exec; their 32-bit wave-mask value does not exist
// in the per-invocation model, and untracked M0/ttmp aren't modeled). SGPR_NULL (field 125) is 0;
// SCC (field 253) is a scalar 0/1 and therefore is representable exactly. Previously other
// untracked Specials silently read as 0 and the shader computed
// garbage (#134); now it rejects, matching the SDWA/DPP reject-rather-than-miscompute discipline.
inline uint32_t operand_bits(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, const Operand& o, bool* ok = nullptr) {
    if (refuse_arbitrary_placeholder_operand(b, rs, in, o, ok)) return b.uconst(0);
    switch (o.kind) {
        case OperandKind::VGPR: {
            // A scalar-spill vgpr (v_writelane slots) has no per-lane data value — reject, don't read 0.
            if (vgpr_is_only_lane_slots(b, rs, o.value)) {
                if (ok) refuse_lane_slot_vector_read(b, in, *ok);
                return b.uconst(0);
            }
            auto it = rs.vreg.find(o.value);
            if (it != rs.vreg.end()) {
                note_zero_seeded_read(b, in, PlaceholderFile::Vector, o.value, it->second);
                return it->second;
            }
            if (!b.is_fragment_packet())
                note_missing_register_read(b, in, PlaceholderFile::Vector, o.value);
            else if (ok)
                *ok = false;
            return b.uconst(0);
        }
        case OperandKind::SGPR: {
            if (rs.unavailable_saved_mask_words.contains(o.value)) {
                if (const uint32_t word = mask_word_by_ballot(b, rs, o.value)) return word;
                return refuse_unavailable_saved_mask_word(b, in, ok);
            }
            // Holding the ENTRY value of M0 as an opaque token (#3133). It is not data, and the
            // register's stale `sreg_input` word is not it either -- reading either here would be
            // exactly the fabricated value the token exists to avoid. Only `s_mov_b32 m0, sSRC`
            // consumes it, and it does so without going through this function.
            // The token is live only while the register still has NO value: any later write that
            // leaves a VALUE -- SMEM, SOP2, anything -- supersedes it, so the check is
            // `token AND untracked` rather than a set that every write site would have to remember
            // to clear. Stray's `0x300c010000` is exactly why: it saves M0 into s0, restores from
            // s0, and then `s_load_dword s0, ...` reuses the register for real data twelve dwords
            // later. A token that outlived that write rejected a legitimate read.
            // A write that deliberately erases its `sreg` value instead -- a VOPC mask destination,
            // `s_getpc_b64`, any unrepresentable write -- leaves a STALE token behind, and a later
            // legitimate read of that register then rejects. That over-rejects rather than
            // fabricates, and it can only cost a shader that already contains a save, every one of
            // which rejected outright before #3133, so it is left as the safe direction.
            // Membership is per-path and gets a meet at every CFG join (`join_entry_m0`): a merge
            // reads absent scalars as `uconst(0)`, so without one the token would come out of a
            // branch as a tracked, fabricated zero.
            if (rs.sreg_entry_m0.contains(o.value) && !rs.sreg.contains(o.value)) {
                if (ok) *ok = false; return b.uconst(0);
            }
            auto it = rs.sreg.find(o.value);
            if (it != rs.sreg.end()) {
                note_zero_seeded_read(b, in, PlaceholderFile::Scalar, o.value, it->second);
                return it->second;
            }
            auto input = rs.sreg_input.find(o.value);
            if (input != rs.sreg_input.end()) return input->second;
            // A proven Wave32 B32 mask occupies one complete physical SGPR. When Vulkan supplies
            // one exact native subgroup per guest wave, its ballot is therefore the architectural
            // scalar dword. GTA V's terrain kernel writes s20 with an explicit VOPC destination,
            // then consumes s20 as ordinary DATA at pc67. The dispatcher MUST analysis filters the
            // Bool lifetime at every block entry, while record_scalar_write ends it on any scalar
            // overwrite, so this cannot resurrect a stale mask after an SGPR is recycled.
            if (b.is_compute && b.wave_size == 32 && b.native_subgroup_size == 32 &&
                rs.sreg_bool_b32.contains(o.value)) {
                auto mask = rs.sreg_bool.find(o.value);
                if (mask != rs.sreg_bool.end()) {
                    if (!ballot_sees_every_lane(b, rs, mask->second))
                        return refuse_unavailable_saved_mask_word(b, in, ok);
                    const uint32_t word = b.native_wave_ballot_half(mask->second, 0);
                    if (word) return word;
                }
                if (ok) *ok = false;
                return b.uconst(0);
            }
            // A persisted B64 wave mask has no ordinary scalar dword unless the transfer proof
            // retained that word explicitly. Reject a data-domain read of either physical half;
            // returning the generic unwritten-SGPR zero here would silently replace live ballot
            // bits after a CFG-dispatcher reload. Bool-domain consumers bypass operand_bits.
            const auto is_b64_mask_base = [&](int base) {
                return rs.sreg_bool.contains(base) &&
                       !rs.sreg_bool_b32.contains(base);
            };
            int mask_base = -1;
            if (is_b64_mask_base(o.value)) mask_base = o.value;
            else if (o.value > 0 && is_b64_mask_base(o.value - 1))
                mask_base = o.value - 1;
            if (mask_base >= 0) {
                if (uses_native_saved_mask_words(b)) {
                    if (const uint32_t word = mask_word_by_ballot(b, rs, o.value)) return word;
                    return refuse_unavailable_saved_mask_word(b, in, ok);
                }
                // The Wave64 MUST analysis in the CFG dispatcher is the lifetime tag that proves
                // this physical word still names the saved B64 predicate rather than recycled
                // scalar scratch. An exact fragment-Wave64 contract or native compute subgroup can
                // materialize that word directly; portable compute dispatchers handle the same
                // FFBH shape in their synchronized common phase below.
                if (b.wave_size == 64 &&
                    (b.is_fragment ||
                     (b.is_compute && b.native_subgroup_size == 64))) {
                    if (!ballot_sees_every_lane(b, rs, rs.sreg_bool.at(mask_base)))
                        return refuse_unavailable_saved_mask_word(b, in, ok);
                    const uint32_t half = b.is_fragment
                        ? b.fragment_wave_ballot_half(
                              rs.sreg_bool.at(mask_base),
                              static_cast<uint32_t>(o.value - mask_base))
                        : b.native_wave_ballot_half(
                              rs.sreg_bool.at(mask_base),
                              static_cast<uint32_t>(o.value - mask_base));
                    if (half) return half;
                }
                if (ok) *ok = false;
            } else if (!b.is_fragment_packet()) {
                note_missing_register_read(b, in, PlaceholderFile::Scalar, o.value);
                if (scalar_word_lost(rs, o.value)) return lost_scalar_marker(b, o.value);
            }
            if (b.is_fragment_packet() && ok) *ok = false;
            return b.uconst(0);
        }
        case OperandKind::InlineInt:   return b.uconst((uint32_t)o.value);
        case OperandKind::InlineFloat: return b.uconst(fbits(inline_float_value((uint32_t)o.value)));
        case OperandKind::Literal:     return b.uconst(in.literal);
        case OperandKind::Special: {
            if (rs.unavailable_saved_mask_words.contains(o.value)) {
                if (const uint32_t word = mask_word_by_ballot(b, rs, o.value)) return word;
                return refuse_unavailable_saved_mask_word(b, in, ok);
            }
            if (o.value == 125) return b.uconst(0);   // SGPR_NULL: the one Special whose data value IS 0
            if (o.value == 253) {                     // SCC scalar source
                // rs.scc == 0 marks SCC poisoned by a 64-bit mask op (its SCC is a cross-lane
                // reduction this model cannot form) — reject rather than read a stale condition.
                if (!rs.scc) { if (ok) *ok = false; return b.uconst(0); }
                return b.sel(rs.scc, b.uconst(1), b.uconst(0));
            }
            // VCC_LO/HI (106/107), ttmp0..15 (108..123) and M0 (124) double as plain scalar SCRATCH
            // in compiled code — the NGG preamble does `s_bfe_u32 vcc_lo, s3, ...` then reads vcc
            // back as data, and DOLL's skinned VS round-trips M0 (`s_mov m0, s4 … s_mov s36, m0`,
            // #273). A scalar write lands in rs.sreg[o.value] (the DST field decodes as SGPR); read
            // it back from there. Only an UNTRACKED read (a VOPC-produced mask, EXEC, SCC, or a
            // never-written scratch) has no representable per-invocation data value.
            if (o.value >= 106 && o.value <= 124) {
                auto it = rs.sreg.find(o.value);
                if (it != rs.sreg.end()) {
                    note_zero_seeded_read(b, in, PlaceholderFile::Scalar, o.value, it->second);
                    return it->second;
                }
            }
            // One Vulkan vertex invocation models one live lane of a virtual guest wave (lane 0),
            // which is also the contract used by vertex MBCNT and BFE-to-mask lowering. A compiler
            // generated NGG prolog may temporarily consume VCC_LO as scalar DATA after a VOPC; in
            // this shell its complete representable dword is therefore exactly {bit0=vcc}. VCC_HI
            // is zero. Compute/fragment keep their real multi-lane masks and must not take this path.
            if (!b.is_compute && !b.is_fragment && (o.value == 106 || o.value == 107))
                return o.value == 106 ? b.sel(rs.vcc, b.uconst(1), b.uconst(0)) : b.uconst(0);
            // VCC/EXEC read as scalar DATA, materialised exactly (#2420/#2481). GTA V computes a
            // descriptor-table pointer from VCC_LO in graphics shaders, and a Wave64 compute kernel
            // negates EXEC as an integer pair (`s_sub_u32 ...,exec_lo`; `s_subb_u32 ...,exec_hi`). A
            // per-invocation bool has no complete 32-bit value for either sequence.
            //
            // `subgroupBallot` supplies those bits EXACTLY, and only under one condition: its .x/.y
            // are lanes 0..31 / 32..63 of THIS SUBGROUP, so it equals the guest wave mask only when
            // the subgroup IS the guest wave. Narrower and it would report half a mask as though it
            // were whole -- a wrong descriptor address, i.e. silent wrong rendering. So the exact-size
            // contract is required, and anything else keeps rejecting exactly as before.
            //
            // This is the final path before the operand is rejected, so it can only turn a previous
            // reject into working code; no shader that already compiled changes.
            const bool reads_vcc = o.value == 106 || o.value == 107;
            const bool reads_exec = o.value == 126 || o.value == 127;
            // VCC_HI is a register of its own in a wave of 32 lanes (ISA 70648 3.9): the mask it may
            // hold is not the upper half of VCC, and its 32 lanes are its whole dword.
            const bool own_mask = o.value == 107 && b.wave_size == 32;
            const auto held = own_mask && rs.sreg_bool_b32.contains(107) ? rs.sreg_bool.find(107)
                                                                         : rs.sreg_bool.end();
            const uint32_t mask = own_mask     ? (held != rs.sreg_bool.end() ? held->second : 0)
                                  : reads_vcc  ? rs.vcc
                                  : reads_exec ? rs.exec
                                               : 0;
            // Host width alone does not authenticate guest entry lanes. Keep ordinary native64
            // scalar fallback under the same raw original-launch premise as producer retention.
            if (mask && b.is_compute && !b.is_fragment && b.wave_size == 64 &&
                b.native_subgroup_size == 64 && !saved_mask_physical_launch_matches_original(b))
                return refuse_unavailable_saved_mask_word(b, in, ok);
            if (own_mask && !mask && b.native_subgroup_size == b.wave_size)
                return refuse_unavailable_saved_mask_word(b, in, ok);
            // A draw whose module takes a ballot runs in subgroups of the guest's wave size.
            const bool pixel_wave = b.is_fragment && !b.is_fragment_packet() && b.wave_size == 64;
            if (mask &&
                (pixel_wave || (b.native_subgroup_size && b.native_subgroup_size == b.wave_size))) {
                if ((reads_vcc && !own_mask && !vcc_ballot_is_guest_word(b, rs, in)) ||
                    !ballot_sees_every_lane(b, rs, mask))
                    return refuse_unavailable_saved_mask_word(b, in, ok);
                const uint32_t which = o.value == 106 || o.value == 126 || own_mask ? 0u : 1u;
                const uint32_t half = pixel_wave ? b.fragment_wave_ballot_half(mask, which)
                                                 : b.native_wave_ballot_half(mask, which);
                if (half) return half;
            }
            // A half of VCC that nothing wrote on this path is an unwritten register like an SGPR.
            if (reads_vcc && !mask && mask_gives_words(b)) {
                note_missing_register_read(b, in, PlaceholderFile::Scalar, o.value);
                return scalar_word_lost(rs, o.value) ? lost_scalar_marker(b, o.value) : b.uconst(0);
            }
            if (ok) *ok = false;
            if (getenv("PROSPER_DBG"))
                std::fprintf(stderr,
                             "[scalar-data-reject] pc=%u special=s%d tracked=%d mask=%d\n",
                             in.pc, o.value, rs.sreg.contains(o.value),
                             rs.sreg_bool.contains(o.value));
            return b.uconst(0);
        }
        default:
            if (ok) *ok = false;
            return b.uconst(0);
    }
}

uint32_t scalar_alu_source_words(const Rdna2Inst& in,
                                 uint32_t source);   // rdna2_instruction_effects.cpp

// May `words` consecutive scalar words starting at `reg` become per-lane mask bits? Not when any is
// the structured emitter's fabricated zero (sreg_merge_placeholder: a one-path write, a loop phi, a
// never-written source), on either stage (#4714, GPU-5/FAIL-1). Not when it is a memory-loaded
// pattern in a fragment shader either: the host's pixel-to-lane assignment is not the PS5's, while
// compute's lane identity is the guest's own, so GTA's scratch pairs keep projecting.
// Applies to compute/fragment with a proved architectural Wave32 or Wave64 lane width.
inline bool scalar_words_projectable(const SpirvCompute& b, const RegState& rs, int reg,
                                     int words) {
    if (!(b.is_compute || b.is_fragment) || (b.wave_size != 64 && b.wave_size != 32)) return true;
    std::set<uint64_t> roots;
    for (int r = reg; r < reg + words; ++r) {
        // A direct-descriptor word in sreg_input, or a copy of one, is real driver data: the
        // exemption lives where absence is decided (sreg_word_may_be_fabricated).
        if (sreg_word_may_be_fabricated(rs, r)) {
            const auto blanket = rs.sreg_loop_blanket.find(r);
            if (blanket == rs.sreg_loop_blanket.end()) return false;
            // admitted on loop-header assumptions, which each loop's back edge checks
            roots.insert(blanket->second.begin(), blanket->second.end());
        }
        if (b.is_fragment && rs.sreg_memory_pattern.contains(r)) return false;
    }
    b.loop_blanket_roots_read.insert(roots.begin(), roots.end());
    return true;
}

// s_and_saveexec_b64 saves into an SGPR pair but also writes EXEC from its source. The other
// saveexec forms take a scalar pair through scalar_pair_lane_bit, which has this guard of its own.
inline bool is_and_saveexec(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeAndSaveexecB64;
}

// Does this instruction write EXEC or VCC (or EXEC through saveexec)?
inline bool writes_lane_mask_register(const Rdna2Inst& in) {
    const bool register_dst =
        in.dst.kind == OperandKind::Special || in.dst.kind == OperandKind::SGPR;
    const int dst = in.dst.value;
    return is_and_saveexec(in) ||
           (register_dst && (dst == 106 || dst == 107 || dst == 126 || dst == 127));
}

// Is source `k` of `in` a scalar DATA operand that may become lane bits? A mask (a Bool in
// sreg_bool, or VCC's live predicate) is not data and is not checked; an inline or literal is real.
inline bool scalar_source_projectable(const SpirvCompute& b, const RegState& rs,
                                      const Rdna2Inst& in, uint32_t k) {
    const Operand& o = in.src[k];
    if (o.kind == OperandKind::Special && o.value == 253)
        return scalar_condition_source_defined(b, rs, in.pc);
    const bool special_data = o.kind == OperandKind::Special && o.value >= 106 && o.value < 124;
    // EXEC is the live lane mask, never data. Admitting it is sound because rs.exec cannot hold a
    // fabricated word: every EXEC writer refuses a non-projectable source at the write rather than
    // dropping EXEC's view (refuse_mask_write).
    const bool special_exec = o.kind == OperandKind::Special && (o.value == 126 || o.value == 127);
    if (o.kind != OperandKind::SGPR && !special_data && !special_exec) return true;
    if ((o.value == 106 || (b.wave_size == 64 && o.value == 107)) && rs.vcc)
        return true;   // the live predicate wins
    if (special_exec) return rs.exec != 0;   // the live execution mask wins
    if (rs.sreg_bool.contains(o.value)) return true;
    // A NEVER-WRITTEN source counts: operand_bits reads its absence as uconst(0).
    return scalar_words_projectable(b, rs, o.value, scalar_alu_source_words(in, k) == 1u ? 1 : 2);
}

// The shared guard for every scalar op that turns scalar DATA words into this lane's EXEC/VCC bit
// through the lane id (s_cselect_b64/b32 into VCC, s_pack into VCC, s_lshl/lshr/bfe_b64 into
// EXEC/VCC, s_bitreplicate, s_mov/logical forms into EXEC/VCC, s_and_saveexec). False when a DATA
// source word is not projectable.
inline bool scalar_data_sources_projectable_into_mask(const SpirvCompute& b, const RegState& rs,
                                                      const Rdna2Inst& in) {
    if (!(b.is_compute || b.is_fragment) || (b.wave_size != 64 && b.wave_size != 32)) return true;
    if (!writes_lane_mask_register(in)) return true;
    if (scalar_reads_scc(in) && !scalar_condition_source_defined(b, rs, in.pc)) return false;
    for (uint32_t k = 0; k < 4; ++k)
        if (!scalar_source_projectable(b, rs, in, k)) return false;
    return true;
}

// A write of scalar DATA into VCC whose source may be fabricated or memory-patterned keeps the data
// words but must not publish a per-lane view of them: VCC is then plain scalar scratch (an address,
// a counter), which the guest reads as data, and a later READ of VCC as a mask finds no view and is
// refused there (its pair projection consults the same marks). Refusing at the write instead
// over-refuses every VCC-as-scratch use of a loop-carried or SMEM-loaded word (Black Flag, #4714).
inline void drop_vcc_mask_view(RegState& rs) {
    rs.vcc = 0;
    for (int half : {106, 107}) {
        rs.sreg_bool.erase(half);
        rs.sreg_bool_narrowed.erase(half);
        rs.sreg_bool_b32.erase(half);
    }
}

// True when the lane-mask write targets only VCC (so dropping its mask view is possible). EXEC
// cannot be left without a view, and s_and_saveexec writes EXEC, so those are refused instead.
inline bool scalar_mask_write_is_vcc_only(const Rdna2Inst& in) {
    return !is_and_saveexec(in) && (in.dst.value == 106 || in.dst.value == 107);
}

// Applies drop_vcc_mask_view when the instruction finishes, if `on`.
struct VccMaskViewDrop {
    SpirvCompute& b;
    RegState& rs;
    int untouched_b32_word = -1;
    bool on = false;
    std::set<uint64_t> projection_roots;
    VccMaskViewDrop(SpirvCompute& builder, RegState& state) : b(builder), rs(state) {}
    VccMaskViewDrop(const VccMaskViewDrop&) = delete;
    VccMaskViewDrop& operator=(const VccMaskViewDrop&) = delete;
    ~VccMaskViewDrop() {
        if (on) {
            retire_scalar_vcc_mask_view(rs, untouched_b32_word);
            return;   // numeric DATA did not publish a predicate, including a preserved neighbor
        }
        if (projection_roots.empty()) return;
        // Plain scalar arithmetic retires VCC's Bool spelling. Its DATA result has not
        // observed any lane bits. Charge the entry guard's provisional projection only
        // when lowering actually publishes a mask; actual source-mask reads charge their
        // own roots during lowering and are never rolled back here.
        if (rs.vcc || rs.sreg_bool.contains(106) || rs.sreg_bool.contains(107))
            b.loop_blanket_roots_read.insert(projection_roots.begin(), projection_roots.end());
    }
};

// The emitters' one-line entry: true means REFUSE (`ok` is cleared) (an EXEC write from a non-projectable source,
// named in the terminal reject line, #3135); a VCC write from one proceeds as data and `drop` takes
// its mask view away when the instruction finishes.
inline bool refuse_mask_write(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                              VccMaskViewDrop& drop, bool& ok) {
    if (in.has_modifier) {   // SDWA/DPP forms are not modelled: refused for every format
        ok = false;
        return true;
    }
    if (!fresh_mask_sources_defined(b, rs, in)) {
        const auto roots = fresh_placeholder_roots(rs, in, b.placeholder_origin_program.get(),
                                                   arbitrary_at_worst(b, rs, in));
        if (!admit_arbitrary_placeholder_read(b, in.pc, ArbitraryPlaceholderRead::FreshMask,
                                              roots)) {
            b.diagnostic.placeholder_origins =
                std::make_shared<const std::string>(format_placeholder_origins(roots));
            b.stage_reject_pc = in.pc;
            b.stage_reject_reason = "fabricated-fresh-mask-source";
            log_recompile_diagnostic(b.diagnostic, "fabricated-fresh-mask-source", "alu",
                                     "pc=%u a fresh predicate requires defined inputs", in.pc);
            // On its own line: SSA ids differ between builds, and the reason above is an identity.
            log_recompile_diagnostic(b.diagnostic, "undefined-mask-source", "consequent", "pc=%u%s",
                                     in.pc, describe_undefined_mask_sources(rs, in).c_str());
            ok = false;
            return true;
        }
    }
    if (in.fmt != Rdna2Format::SOP1 && in.fmt != Rdna2Format::SOP2) return false;
    const auto roots_before =
        scalar_mask_write_is_vcc_only(in) ? b.loop_blanket_roots_read : std::set<uint64_t>{};
    const bool projectable = scalar_data_sources_projectable_into_mask(b, rs, in);
    if (scalar_mask_write_is_vcc_only(in)) {
        // This preflight does not know whether the selected route will publish a mask
        // or keep VCC as numeric scratch. Keep only its newly introduced obligations
        // provisional. Existing obligations, and later real mask reads, stay committed.
        for (auto root = b.loop_blanket_roots_read.begin();
             root != b.loop_blanket_roots_read.end();) {
            if (!roots_before.contains(*root)) {
                drop.projection_roots.insert(*root);
                root = b.loop_blanket_roots_read.erase(root);
            } else {
                ++root;
            }
        }
    }
    if (projectable) return false;
    if (b.wave_size == 64 && scalar_write_width(in) == 2 && admit_arbitrary_scalar_mask(b, rs, in))
        return false;
    if (scalar_mask_write_is_vcc_only(in)) {
        drop.on = true;   // VCC as scalar scratch: data kept, no lane view
        if (b.wave_size == 32 && scalar_write_width(in) == 1)
            drop.untouched_b32_word = 213 - in.dst.value;
        return false;
    }
    b.stage_reject_pc = in.pc;
    b.stage_reject_reason = "scalar-fabricated-lane-mask";
    ok = false;
    return true;
}

// b32_source_word_defined for every operand, where a word that only a loop header marked
// (sreg_loop_blanket) counts as defined: the read is recorded, and the loop's back edge refuses the
// program if the value it hands back was not defined. A counter's low bits held in VCC_LO
// (`s_and_b32 vcc_lo, counter, 1`) are data in every lap, not a lane mask.
inline bool scalar_words_defined_in_loop(const SpirvCompute& b, const RegState& rs,
                                         std::initializer_list<Operand> operands) {
    std::set<uint64_t> roots;
    for (const Operand& operand : operands) {
        if (b32_source_word_defined(rs, operand)) continue;
        const bool is_word =
            operand.kind == OperandKind::SGPR ||
            (operand.kind == OperandKind::Special && operand.value >= 106 && operand.value <= 124);
        if (!is_word || !sreg_word_blanket_only(rs, operand.value)) return false;
        const auto& assumed = rs.sreg_loop_blanket.at(operand.value);
        roots.insert(assumed.begin(), assumed.end());
    }
    b.loop_blanket_roots_read.insert(roots.begin(), roots.end());
    return true;
}

// A structured merge can leave placeholders in unrelated words without invalidating fresh SCC
// or VCC data. Reconstruct the complete mask only from two definite scalar words; map membership
// alone is not enough after a merge. CONFIDENCE: HIGH -- RDNA2 ISA 70648 sections 5.2 and 12.1:
// explicit SCC is zero-extended 0/1, and B32 logical writes preserve the untouched VCC dword.
inline bool vcc_b32_scalar_pair_defined(const SpirvCompute& b, const RegState& rs,
                                        const Rdna2Inst& in) {
    if (b.vcc_b32_scalar_pair_pcs.contains(in.pc)) return true;
    if ((!b.is_compute && !b.is_fragment) || b.wave_size != 64) return false;
    Operand sibling;
    sibling.kind = OperandKind::Special;
    sibling.value = in.dst.value == 106 ? 107 : 106;
    return scalar_words_defined_in_loop(b, rs, {in.src[0], in.src[1], sibling});
}

inline bool vcc_b32_scalar_write_proven(const SpirvCompute& b, const RegState& rs,
                                        const Rdna2Inst& in) {
    return !b.is_compute || b.wave_size != 64 || rs.scalar_presence_has_no_placeholders ||
           b.vcc_b32_scalar_result_pcs.contains(in.pc) ||
           b.vcc_local_scalar_write_pcs.contains(in.pc) ||
           (b.vcc_b32_low_only_pcs.contains(in.pc) &&
            scalar_words_defined_in_loop(b, rs, {in.src[0], in.src[1]})) ||
           vcc_b32_scalar_pair_defined(b, rs, in);
}

// The VCC sibling word of a B32 write is combined into the lane bit: when it is not projectable the
// view is dropped (data only) and the emitter returns. True means "handled, return now".
inline bool vcc_sibling_unavailable(const SpirvCompute& b, RegState& rs, int sibling,
                                    const decltype(RegState::sreg)::iterator& word, bool& ok) {
    if (word == rs.sreg.end()) {
        ok = false;
        return true;
    }
    if (scalar_words_projectable(b, rs, sibling, 1)) return false;
    drop_vcc_mask_view(rs);
    return true;
}

// A B64 wave-mask logical (s_and_b64 and family) whose operand is an ordinary scalar DATA pair:
// project the pair onto this invocation's lane bit -- this lane's 32-bit half, then its bit -- so
// it joins the per-invocation Bool representation. Returns 0 when the projection is not admitted,
// and the caller refuses. Both words must exist.
//
// Compute (Wave64) projects any present pair that carries no fabricated-zero mark (#4714): GTA
// copies EXEC_LO/HI ballots into scalar scratch and intersects that pair with VCC at pc1467; Sonic
// Frontiers Cyber Space intersects s[0:1]={1,1}.
//
// Wave64 fragment (#4706) is admitted only when three things hold, because RECOMPILER_REMAINING.md's
// #2790 row records why presence alone proves nothing there:
//   1. Lane identity. guest_lane_id() is subgroup_local_id() under the stage's enforced 64-lane
//      (or partial-wave) subgroup contract, so a word that IS a ballot of this wave projects back
//      onto exactly the lanes it came from. Kena's 0x5008cc0000 reaches this by spilling a compare
//      mask with v_writelane (which stores the exact ballot words) and reloading it with
//      v_readlane before `s_and_b64 s[30:31], s[30:31], s[36:37]` at pc308.
//   2. Definite assignment. The structured emitter's if-merges and loop phis fill a register that
//      is absent on one edge with a fabricated zero. `sreg_merge_placeholder` marks such words and
//      every word computed from one: through explicit sources, a destination's own old bits
//      (s_bitset*, s_cmov*), SCC (s_cmp -> s_cselect, s_addc/s_subb), a spill slot, the special
//      data words (VCC, ttmp, M0), and a source that was never written (operand_bits' zero).
//      Spill-slot marks are joined at merges and loop exits like SGPR marks, and a loop exit
//      takes the marks its check block had. A marked word refuses instead of projecting.
//   3. Not a memory pattern. A per-lane pattern loaded from memory (SMEM, or scalar ALU over one)
//      is not a ballot of this wave: unless it is all-0 or all-1, it would select different pixels
//      than on PS5, because the host's pixel-to-lane assignment is not the PS5's. Such a word
//      refuses.
// A fragment's user-data word is the same number in every lane and no ballot of this wave either, so
// it carries the memory mark from launch (graphics_user_data_entry.cpp) and refuses under rule 3. One
// that the draw does not supply counts as never-written and refuses too.
// In a CFG-dispatcher case, SGPR words are proven by load_state's Wave64 MUST filter, and every
// reloaded spill slot is marked (slots carry no definite-write fact across a case edge), so a
// projection of a fabricated slot refuses there. Ordinary VGPR relays retain their provenance
// through moves, ALU results, lane reads and control-flow reloads (#4787). Compute consults the
// fabricated-zero mark too; MEMORY stays fragment-only because compute retains guest-lane identity.
// The bit of this lane in a mask of two dwords: the inverse of a ballot.
inline uint32_t lane_bit_of_words(SpirvCompute& b, uint32_t lo, uint32_t hi) {
    // The subgroup-local index if native 64, or guest_lane_id.
    const uint32_t lane = b.native_subgroup_size == 64
                              ? b.ibin(Op_BitwiseAnd, b.subgroup_local_id(), b.uconst(63))
                              : b.ibin(Op_BitwiseAnd, b.guest_lane_id(), b.uconst(63));
    const uint32_t word = b.sel(b.ucmp(Op_UGreaterThanEqual, lane, b.uconst(32)), hi, lo);
    const uint32_t bit = b.ibin(Op_BitwiseAnd, lane, b.uconst(31));
    return b.ucmp(Op_INotEqual,
                  b.ibin(Op_BitwiseAnd, b.ibin(Op_ShiftRightLogical, word, bit), b.uconst(1)),
                  b.uconst(0));
}

inline uint32_t scalar_pair_lane_bit(SpirvCompute& b, RegState& rs, const Rdna2Inst& in,
                                     const Operand& o) {
    if (!(b.is_compute || b.is_fragment) || b.wave_size != 64) return 0;
    if (o.kind != OperandKind::SGPR &&
        !(o.kind == OperandKind::Special && (o.value == 106 || o.value == 107)))
        return 0;
    if (!scalar_words_projectable(b, rs, o.value, 2) && !admit_arbitrary_scalar_mask(b, rs, in))
        return 0;
    auto scalar_word = [&](int reg, uint32_t& value) {
        if (auto current = rs.sreg.find(reg); current != rs.sreg.end()) {
            value = current->second;
            return true;
        }
        if (auto input = rs.sreg_input.find(reg); input != rs.sreg_input.end()) {
            value = input->second;
            return true;
        }
        return false;
    };
    uint32_t lo = 0, hi = 0;
    if (!scalar_word(o.value, lo) || !scalar_word(o.value + 1, hi)) return 0;
    return lane_bit_of_words(b, lo, hi);
}

// The same for the mask of a Wave32 compute program, which is one word. VCC_LO and VCC_HI are such words
// too, while no mask of this compile lives in them.
inline uint32_t wave32_word_lane_bit(SpirvCompute& b, RegState& rs, const Rdna2Inst& in,
                                     const Operand& o) {
    const bool vcc_word = o.value == 106 || o.value == 107;
    if (b.wave_size != 32 || !b.is_compute ||
        (o.kind != OperandKind::SGPR && !(o.kind == OperandKind::Special && vcc_word)) ||
        (o.value == 106 && rs.vcc) || (vcc_word && rs.sreg_bool_b32.contains(o.value)) ||
        (!scalar_words_projectable(b, rs, o.value, 1) &&
         !admit_arbitrary_scalar_mask(b, rs, in, 1)))
        return 0;
    const auto word = rs.sreg.find(o.value), input = rs.sreg_input.find(o.value);
    if (word == rs.sreg.end() && input == rs.sreg_input.end()) return 0;
    const uint32_t bits = word != rs.sreg.end() ? word->second : input->second;
    const uint32_t lane = b.ibin(Op_BitwiseAnd, b.guest_lane_id(), b.uconst(31));
    return b.ucmp(Op_INotEqual,
                  b.ibin(Op_BitwiseAnd, b.ibin(Op_ShiftRightLogical, bits, lane), b.uconst(1)),
                  b.uconst(0));
}

// The f16 bit pattern an inline float constant supplies in a 16-bit operand position (ISA Table 10
// lists per-width encodings: "0.5 ... half: 0x3800" etc.). Only 1/(2*pi) (code 248, 0x3118) differs
// from rounding the f32 value — the f32 table entry 0.15915494 would round to a different last bit
// than the documented operand, so 16-bit consumers must use these bits, not the f32 constant.
inline uint32_t inline_float_f16_bits(int code) {
    switch (code) {
        case 240: return 0x3800u; case 241: return 0xB800u;   // +/-0.5
        case 242: return 0x3C00u; case 243: return 0xBC00u;   // +/-1.0
        case 244: return 0x4000u; case 245: return 0xC000u;   // +/-2.0
        case 246: return 0x4400u; case 247: return 0xC400u;   // +/-4.0
        case 248: return 0x3118u;                             // 1/(2*pi)
        default:  return 0;
    }
}

// The 32-bit dword an inline constant places on the source bus when the consuming operand is
// 16 bits wide. Hardware materializes the constant at the OPERAND's width and leaves the rest of
// the dword ZERO, so the packed operand is simply that dword: an inline FLOAT contributes its
// documented f16 encoding in [15:0] and 0 in [31:16] — it is NOT duplicated into the high half —
// while an inline INT is its sign-extended two's-complement dword, which is why `-1` legitimately
// reads 0xffff in BOTH halves but `1` reads 0 in the high one. A half select (VOP3P OPSEL /
// OPSEL_HI, VOP3 OPSEL) therefore applies to an inline constant exactly as it does to a register:
// it is NEVER a no-op. Returns false when `o` is not an inline constant.
//
// VERIFIED (llvm-mc gfx1030 literal folding, both directions — #2119):
//   `v_pk_add_f16 v0, 0x00003c00, v1` canonicalizes to `v_pk_add_f16 v0, 1.0, v1`, while
//   `0x3c003c00` stays a 32-bit literal. The fold is value-preserving, so inline `1.0` IS
//   0x00003c00 in a packed f16 operand. The integer side rules out "the assembler simply never
//   folds packed literals": 0x00000001 folds to `1` and 0xffffffff to `-1`, but 0x00010001 does
//   not fold. Identical on gfx1010/1030/1100/1200 — there is NO gfx10-vs-gfx11 split here, and
//   #2119 was filed supposing one. The ISA is consistent with this and states no replication
//   rule: VOP3P pseudocode simply reads S0[31:16] for the high result, and the inline-constant
//   table gives a half-precision constant as a 16-bit pattern ("half: 0x3118"). CONFIDENCE: HIGH.
//
// Three f16 paths used to hardcode the LOW half here and call the select a no-op; kernels
// 32r14a/b/c in test_rdna2_to_spirv pin the high-half value each one now reads.
inline bool inline_16bit_operand_dword(const Operand& o, uint32_t& out) {
    if (o.kind == OperandKind::InlineFloat) {
        out = inline_float_f16_bits(o.value);
        return true;
    }
    if (o.kind == OperandKind::InlineInt) {
        out = static_cast<uint32_t>(o.value);
        return true;
    }
    return false;
}

// Predicate a just-computed VGPR write against EXEC: under a narrowed mask, inactive lanes keep their
// prior value. A no-op when EXEC is full (the straight-line common case), so nothing is perturbed.
inline void predicate_write(SpirvCompute& b, RegState& rs, int idx, uint32_t old_val) {
    if (rs.exec_narrowed) rs.vreg[idx] = b.sel(rs.exec, rs.vreg[idx], old_val);
    // A VGPR can be recycled after serving as a v_writelane scalar-spill array. Any ordinary
    // per-lane write starts a new register lifetime, so later ALU/EXP reads must see that value
    // rather than rejecting it as a stale cross-lane spill. Blasphemous 2 does exactly this after
    // an image_sample overwrites the shader's early scalar-spill v11 (#652).
    if (rs.vgpr_lane_slots.count(idx) || rs.vgpr_lane_mask_slots.count(idx))
        rs.invalidated_vgpr_lane_slots.insert(idx);
    if (!rs.exec_narrowed)
        rs.lost_vgpr_lane_spills.erase(idx);
    else if (rs.vgpr_lane_slots.count(idx) || rs.vgpr_lane_mask_slots.count(idx))
        rs.lost_vgpr_lane_spills.insert(idx);
    rs.vgpr_lane_slots.erase(idx);
    rs.vgpr_lane_mask_slots.erase(idx);
}
inline uint32_t vreg_old(SpirvCompute& b, RegState& rs, int idx) {
    auto it = rs.vreg.find(idx);
    return it == rs.vreg.end() ? b.uconst(0) : it->second;
}

// ds_read_b32 ... gds in a compute stage (#4553): the read of what the plain GDS store
// (ds_write_b32 ... gds, in emit_alu's DS case) and the append/consume counters wrote, one dword of
// the internal GDS buffer every dispatch shares. Same address as the store: ADDR + OFFSET, wrapped
// at the 64 KiB share. An inactive lane keeps its register.
// MOUSE: P.I. For Hire copies a counter out of GDS into a buffer this way every frame
// (`d8da0000 00000000`, ds_read_b32 v0, v0 gds), with `s_bfm_b32 m0, 2, 14` just before it:
// M0 = 0x0000c000, a zero base in M0[31:16]. So the base the append/consume forms below add is
// left out here, as it is in the store. A plain GDS read or store under a non-zero base has not
// been seen. CONFIDENCE: MED.
inline bool emit_compute_gds_read(SpirvCompute& b, RegState& rs, const Rdna2Inst& in) {
    const uint32_t old = vreg_old(b, rs, in.dst.value);
    const uint32_t address = b.ibin(
        Op_BitwiseAnd, b.ibin(Op_IAdd, vreg_old(b, rs, in.src[0].value), b.uconst(in.literal)),
        b.uconst(0xFFFFu));
    rs.vreg[in.dst.value] = b.compute_gds_load(b.ibin(Op_ShiftRightLogical, address, b.uconst(2)));
    predicate_write(b, rs, in.dst.value, old);
    return true;
}

// DS_APPEND/DS_CONSUME use M0 as two different architectural layouts. For LDS, M0[15:0]
// is the byte base. For GDS, M0[31:16] is the 16-bit byte base and M0[15:0] is the
// allocation size. Astro Bot supplies M0=0x0c600020 and resets the resulting counters at
// 0xc70..0xc7c; treating the low size field as the base instead placed them at 0x30..0x3c,
// where they accumulated without bound (#1742). The final 16-bit mask is part of both address
// domains and keeps base+offset arithmetic wrapping at the 64 KiB share boundary.
inline uint32_t ds_append_consume_index(SpirvCompute& b, uint32_t m0, uint32_t literal, bool gds) {
    const uint32_t base = gds
        ? b.ibin(Op_ShiftRightLogical, m0, b.uconst(16))
        : b.ibin(Op_BitwiseAnd, m0, b.uconst(0xffffu));
    const uint32_t byte_addr = b.ibin(
        Op_BitwiseAnd, b.ibin(Op_IAdd, base, b.uconst(literal)), b.uconst(0xffffu));
    return b.ibin(Op_ShiftRightLogical, byte_addr, b.uconst(2));
}

// Exact in-place integer-add DPP row reduction emitted by GTA V compute shaders. Keeping the
// register/control contract shared between the ordinary emitter and CFG dispatcher prevents one
// path from silently widening beyond the reviewed full-mask, BC0 VDST/SRC0/SRC1 shape.
inline bool is_inplace_vadd_nc_u32_dpp_row_shr(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::VOP2 && in.opcode == 0x25 && in.has_dpp &&
        !in.dpp_bound_ctrl && in.dpp_ctrl >= 0x111u && in.dpp_ctrl <= 0x11fu &&
        in.dpp_row_mask == 0xfu && in.dpp_bank_mask == 0xfu &&
        in.dst.kind == OperandKind::VGPR && in.src[0].kind == OperandKind::VGPR &&
        in.src[1].kind == OperandKind::VGPR && in.dst.value == in.src[0].value &&
        in.dst.value == in.src[1].value;
}

// Kena's merged-NGG packer adds a bounded ROW_SHR:N source to the current lane's SRC1 and
// writes a distinct destination. BOUND_CTRL=1 substitutes zero at the 16-lane row edge.
// GTA's unbounded in-place reduction above has a different invalid-source write rule.
inline bool is_vadd_nc_u32_dpp_row_shr_bounded(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::VOP2 && in.opcode == 0x25 && in.has_dpp &&
        in.dpp_bound_ctrl && in.dpp_ctrl >= 0x111u && in.dpp_ctrl <= 0x11fu &&
        in.dpp_row_mask == 0xfu && in.dpp_bank_mask == 0xfu &&
        in.dst.kind == OperandKind::VGPR && in.src[0].kind == OperandKind::VGPR &&
        in.src[1].kind == OperandKind::VGPR &&
        in.src[0].value == in.src[1].value;
}

// The same bounded ROW_SHR:N shape as an OR: Kena's culling NGG VS programs build a wave-wide OR of
// their primitive masks with an in-place v_or_b32 ladder (ROW_SHR:1,2,4,8, BOUND_CTRL=1), then
// cross rows with v_permlanex16 (#3135 P7). A source unavailable at the row edge reads zero, and
// OR with zero keeps the lane's own SRC1, so the write is unconditional like the bounded ADD's.
inline bool is_vor_b32_dpp_row_shr_bounded(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::VOP2 && in.opcode == 0x1c && in.has_dpp && !in.has_sdwa &&
           in.dpp_bound_ctrl && in.dpp_ctrl >= 0x111u && in.dpp_ctrl <= 0x11fu &&
           in.dpp_row_mask == 0xfu && in.dpp_bank_mask == 0xfu &&
           in.dst.kind == OperandKind::VGPR && in.src[0].kind == OperandKind::VGPR &&
           in.src[1].kind == OperandKind::VGPR && in.src[0].value == in.src[1].value;
}

// Either bounded ROW_SHR form: the NGG workgroup shell routes both through the phased dispatcher.
inline bool is_dpp_row_shr_bounded(const Rdna2Inst& in) {
    return is_vadd_nc_u32_dpp_row_shr_bounded(in) || is_vor_b32_dpp_row_shr_bounded(in);
}

enum class DppRowRor8Op : uint32_t {
    None = 0,
    MovB32 = 1,
    MinF32 = 2,
    MaxF32 = 3,
    AddF32 = 4,
};

// The XOR stride a DPP control applies to the lane id, or 0 if the control is not in this family.
//
// ROW_ROR:8 (0x128) and ROW_XMASK:n (0x160..0x16f) are one family: ROW_XMASK:n is XOR n by
// definition, and XOR 8 is exactly (row_lane - 8) modulo 16, so ROW_ROR:8 IS ROW_XMASK:8. The
// emitter already lowered the 8 case through an XOR; this only lets the other strides reach it.
//
// XMASK:0 is included: its stride is the identity, which is a legal permutation. It was once excluded
// because a no-op is hard to tell from a decode error BY ITS RESULT -- a statement about diagnosis,
// not about whether the guest may issue the instruction.
// Membership and stride are SEPARATE answers. Folding them into one return made 0 mean both "stride
// zero" and "not in this family", which excluded ROW_XMASK:0 -- a legal member whose stride happens to
// be the identity. That is a representation artifact, not a semantic reason to refuse a guest
// instruction, so the caller asks the two questions independently.
inline bool dpp_row_xor_ctrl(uint32_t dpp_ctrl, uint32_t* stride = nullptr) {
    uint32_t s = 0;
    if (dpp_ctrl == 0x128u) s = 8u;
    else if (dpp_ctrl >= 0x160u && dpp_ctrl <= 0x16fu) s = dpp_ctrl - 0x160u;
    else return false;
    if (stride) *stride = s;
    return true;
}

// Exact bounded row-rotate family emitted by GTA V's screen-space compute passes. The decoder has
// already proved FI=0/no source modifiers; repeat every retained control field here so the ordinary
// emitter and CFG dispatcher share one fail-closed contract. VOP1 MOV has only the permuted SRC0;
// VOP2 float operations combine that value with the destination lane's unpermuted SRC1.
inline DppRowRor8Op dpp_row_ror8_op(const Rdna2Inst& in) {
    if (!in.has_dpp || !in.dpp_bound_ctrl || !dpp_row_xor_ctrl(in.dpp_ctrl) ||
        in.dpp_row_mask != 0xfu || in.dpp_bank_mask != 0xfu ||
        in.dst.kind != OperandKind::VGPR || in.src[0].kind != OperandKind::VGPR)
        return DppRowRor8Op::None;
    if (in.fmt == Rdna2Format::VOP1 && in.opcode == 0x01)
        return DppRowRor8Op::MovB32;
    if (in.fmt != Rdna2Format::VOP2 || in.src[1].kind != OperandKind::VGPR)
        return DppRowRor8Op::None;
    if (in.opcode == 0x0f) return DppRowRor8Op::MinF32;
    if (in.opcode == 0x10) return DppRowRor8Op::MaxF32;
    // The portable service rotates by eight. Keep newly admitted ADD narrower than the older
    // MOV/MIN/MAX row-XOR classifier; another XOR stride needs its own per-event lane address.
    if (in.opcode == 0x03 && in.dpp_ctrl == 0x128u && in.n_src == 2 && !in.has_modifier &&
        !in.has_sdwa && !in.clamp && !in.omod && !in.src_neg[0] && !in.src_neg[1] &&
        !in.src_abs[0] && !in.src_abs[1])
        return DppRowRor8Op::AddF32;
    return DppRowRor8Op::None;
}

// May the DPP16 row-XOR family be lowered as a pure SOURCE transform for this instruction?
//
// This is the same argument the ROW_SHR fragment path already makes in rdna2_emit_alu.cpp, applied
// to the row-XOR family: DPP16 rewrites SRC0 and nothing else, so both halves of the lowering (the
// shuffle, and bound_ctrl's zero for an invalid source) are opcode-INDEPENDENT. Every VOP2 whose
// only architectural result is VDST therefore lowers identically, and a per-opcode allow-list
// silently drops every shader using any other one.
//
// The CFG dispatcher needs to NAME the reduction it re-implements; its ADD service is narrowly
// restricted to ROW_ROR:8. This predicate is for the ordinary emitter,
// which needs no name because it does not re-implement anything -- it permutes SRC0 and then emits
// the instruction it already emits.
//
// Fail-closed where the shape really differs: the carry trio (v_add_co_ci_u32, v_sub_co_ci_u32,
// v_subrev_co_ci_u32) writes VCC as well as VDST, and a bound_ctrl-disabled lane would have to
// preserve its old VCC bit too, which the epilogue does not restore.
//
// Uncharted: Legacy of Thieves (#3616) is the title that needed it: two programs of its
// full-resolution compute chain are refused for `v_add_f32_dpp row_xmask:4` and `v_or_b32_dpp
// row_ror:8` -- the same permutation the admitted MIN/MAX packets use, with a different combiner.
inline bool dpp_row_xor_source_transform_ok(const Rdna2Inst& in) {
    if (!in.has_dpp || !in.dpp_bound_ctrl || !dpp_row_xor_ctrl(in.dpp_ctrl) ||
        in.dpp_row_mask != 0xfu || in.dpp_bank_mask != 0xfu ||
        in.dst.kind != OperandKind::VGPR || in.src[0].kind != OperandKind::VGPR)
        return false;
    if (in.fmt == Rdna2Format::VOP1) return in.opcode == 0x01;          // v_mov_b32
    if (in.fmt != Rdna2Format::VOP2 || in.src[1].kind != OperandKind::VGPR) return false;
    return in.opcode != 0x28u && in.opcode != 0x29u && in.opcode != 0x2au;
}

// Exact identity-QUAD_PERM tail of the same reduction. No value crosses lanes; ROW_MASK selects
// the architectural DPP16 rows that execute, while the other rows preserve VDST.
inline bool is_vadd_nc_u32_dpp_partial_row(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::VOP2 && in.opcode == 0x25 && in.has_dpp && !in.dpp_bound_ctrl &&
           in.dpp_ctrl == 0xe4u && in.dpp_bank_mask == 0xfu && in.dst.kind == OperandKind::VGPR &&
           in.src[0].kind == OperandKind::VGPR && in.src[1].kind == OperandKind::VGPR;
}

}  // namespace prosper::gpu
