// sop1_data_routes.cpp — SOP1 scalar-data routes that are not plain u32 functions (getpc, flbit, bitset, bitreplicate, entry-M0).
// Relocated verbatim from emit_alu's SOP1 case by tools/refactor/extract_case_routes.py (ADR 0012).
// These routes still emit SPIR-V directly; they are the mask-domain and proof-carrying shapes the
// IR does not model yet. Each returns nullopt when the instruction is not its shape.
#include "gpu/recompiler/ir/lower/scalar_lowering_internal.hpp"
#include "gpu/recompiler/ir/lower/scalar_word_source.hpp"
#include "gpu/recompiler/ir/ops/scalar_bit_write.hpp"
#include "gpu/recompiler/ir/ops/scalar_integer64_values.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"

namespace prosper::gpu::ir {

std::optional<bool> Sop1Lowering::route_not_vcc_half_self() {
    if ((b.is_compute || b.is_fragment) && in.opcode == 0x07 &&
        (in.dst.value == 106 || in.dst.value == 107) &&
        in.src[0].value == in.dst.value &&
        !rs.sreg.contains(in.src[0].value)) {
        // s_not_b32 on one physical VCC half updates only those 32 guest lanes. Large
        // Wave64 compute kernels use `v_cmp ... vcc; s_not_b32 vcc_lo,vcc_lo;
        // s_mov_b64 exec,vcc` to select the complement for lanes 0..31 while retaining the
        // original predicate for lanes 32..63. The per-invocation Bool already represents
        // this lane's VCC bit, so select the inversion only in the addressed half.
        uint32_t lane = b.ibin(Op_BitwiseAnd, b.guest_lane_id(),
                               b.uconst(b.wave_size - 1));
        const uint32_t in_half = in.dst.value == 106
            ? b.ucmp(Op_ULessThan, lane, b.uconst(32))
            : b.ucmp(Op_UGreaterThanEqual, lane, b.uconst(32));
        if (!rs.vcc) { ok = false; return true; }
        rs.vcc = b.bsel(in_half, b.logical_not(rs.vcc), rs.vcc);
        rs.sreg_bool[in.dst.value] = rs.vcc;
        rs.sreg_bool_narrowed[in.dst.value] = true;
        if (b.allow_b32_masks) rs.sreg_bool_b32.insert(in.dst.value);
        rs.sreg.erase(in.dst.value);
        rs.sreg_srt.erase(in.dst.value);
        rs.scc = 0; // SCC=(complete written dword != 0) needs a guest-half reduction.
        return true;
    }
    return std::nullopt;
}

std::optional<bool> Sop1Lowering::route_getpc_b64() {
    if (in.opcode == 0x1f) {   // s_getpc_b64
        // Accepted ONLY when the pcrel pre-pass FOLDED an embedded-table load from this
        // shader — the pair then only feeds that folded chain. Otherwise the PC would flow
        // into unmodeled address math: keep rejecting.
        if (rs.mubuf_pcrel_tables.empty() && rs.smem_pcrel_tables.empty() &&
            rs.mtbuf_pcrel_tables.empty()) {
            ok = false; return true;
        }
        for (int k = 0; k < 2; k++) {
            rs.sreg.erase(in.dst.value + k); rs.sreg_srt.erase(in.dst.value + k);
        }
        return true;
    }
    return std::nullopt;
}

std::optional<bool> Sop1Lowering::route_bcnt1_b64_one_lane() {
    if (in.opcode == 0x10 && b.ngg_one_lane) { // s_bcnt1_i32_b64
        // NGG's final primitive packing counts active bits in a saved wave mask. A Vulkan
        // vertex invocation models one guest lane, so the population count of that lane's
        // Boolean mask is exactly 0 or 1. Keep the result in the ordinary scalar-data domain
        // for the following integer packing arithmetic.
        uint32_t mask = 0;
        if (in.src[0].value == 106 || in.src[0].value == 107) mask = rs.vcc;
        else if (in.src[0].value == 126 || in.src[0].value == 127) mask = rs.exec;
        else if (in.src[0].kind == OperandKind::SGPR) {
            auto it = rs.sreg_bool.find(in.src[0].value);
            if (it != rs.sreg_bool.end()) mask = it->second;
        }
        if (!mask) { ok = false; return true; }
        rs.sreg[in.dst.value] = b.sel(mask, b.uconst(1), b.uconst(0));
        rs.sreg_srt.erase(in.dst.value);
        return true;
    }
    return std::nullopt;
}

std::optional<bool> Sop1Lowering::route_ff1_b64_one_lane() {
    if (in.opcode == 0x14 && b.ngg_one_lane) { // s_ff1_i32_b64
        // RDNA2 returns the bit index of the first set bit, or -1 for an empty mask.
        // The exact Astro NGG projection represents guest lane zero only, so a tracked
        // mask has either that bit set (result 0) or no bits set (result 0xffffffff).
        uint32_t mask = 0;
        if (in.src[0].value == 106 || in.src[0].value == 107) mask = rs.vcc;
        else if (in.src[0].value == 126 || in.src[0].value == 127) mask = rs.exec;
        else if (in.src[0].kind == OperandKind::SGPR) {
            auto it = rs.sreg_bool.find(in.src[0].value);
            if (it != rs.sreg_bool.end()) mask = it->second;
        }
        if (!mask) { ok = false; return true; }
        rs.sreg[in.dst.value] = b.sel(mask, b.uconst(0), b.uconst(0xffffffffu));
        rs.sreg_srt.erase(in.dst.value);
        rs.sreg_bool.erase(in.dst.value);
        rs.sreg_bool_narrowed.erase(in.dst.value);
        return true;
    }
    return std::nullopt;
}

// The bit counts and scans over a 32- or 64-bit source that is data or a live mask.
std::optional<bool> Sop1Lowering::route_bit_scan() {
    const bool wide = in.opcode == kSop1OpcodeFlbitI32B64 || in.opcode == kSop1OpcodeFlbitI32I64 ||
                      in.opcode == kSop1OpcodeFf0I32B64 || in.opcode == kSop1OpcodeFf1I32B64 ||
                      in.opcode == kSop1OpcodeBcnt0I32B64;
    if (wide || in.opcode == kSop1OpcodeFlbitI32B32) {
        // s_flbit_i32_b32 / s_flbit_i32_b64: the count of leading zeros in the UNSIGNED
        // 32/64-bit source, or -1 when the source is zero. Unlike s_ff1/s_bcnt above, the
        // operand here is ordinary scalar DATA, not a wave mask — Sonic Racing:
        // CrossWorlds' downsample kernel does `s_flbit_i32_b64 vcc_lo, s[14:15]` and
        // immediately `s_sub_i32 vcc_lo, 64, vcc_lo`, i.e. it is computing the index of the
        // highest set bit (a log2 / mip count), then feeds that to v_ldexp_f32 (#2013).
        // VERIFIED(round-trip llvm-mc gfx1030): the live word `beea160e` is
        // `s_flbit_i32_b64 vcc_lo, s[14:15]`, and 0x15 is the same operation over one word.
        if (in.dst.value == 126 || in.dst.value == 127) { ok = false; return true; }
        uint32_t low = 0, high = b.uconst(0);
        const Operand& source = in.src[0];
        // Wave32 has no use for EXEC_HI, and what it holds there is not modelled.
        if (wide && source.value == 126 && source.kind == OperandKind::Special &&
            b.wave_size == 32) {
            ok = false;
            return true;
        }
        // S0 may be a live mask, EXEC included: Blood of Dawnwalker finds the last active lane.
        if (source.kind == OperandKind::SGPR ||
            (source.kind == OperandKind::Special &&
             ((source.value >= 106 && source.value < 124) || source.value == 126))) {
            const auto first = scalar_source_word(b, rs, in, source, 0, ok);
            const auto second = wide ? scalar_source_word(b, rs, in, source, 1, ok) : high;
            if (!first || !second) {
                ok = false;
                return true;
            }
            low = *first;
            high = *second;
        } else if (source.kind == OperandKind::InlineInt) {
            low = b.uconst(static_cast<uint32_t>(source.value));
            if (wide) high = b.uconst(source.value < 0 ? UINT32_MAX : 0u);
        } else if (source.kind == OperandKind::Literal) {
            low = b.uconst(in.literal);
        } else {
            ok = false; return true;
        }
        const auto* value_def = find_scalar_integer64_value_op(in.fmt, in.opcode);
        if (!value_def) {
            ok = false;
            return true;
        }
        b.uconst(0xffffffffu);   // the "no bit set" answer keeps its place in the constant order
        const uint32_t result =
            emit_scalar_integer64_value(b, *value_def, [&](Scalar64Source word) {
                return word == Scalar64Source::S0Lo ? low : high;
            }).first;
        retire_scalar_data_word_mask(rs, in.dst.value);
        rs.sreg[in.dst.value] = result;
        rs.sreg_srt.erase(in.dst.value);
        if (in.opcode == kSop1OpcodeBcnt0I32B64) rs.scc = b.ucmp(Op_INotEqual, result, b.uconst(0));
        // The live destination is VCC_LO used purely as scalar data. Overwriting the
        // physical register destroys whatever predicate the pair held, so drop the tracked
        // mask instead of leaving a stale one: a later consumer of VCC then fails visibly
        // rather than branching on a value the guest has already overwritten.
        if (in.dst.value == 106 || in.dst.value == 107) rs.vcc = 0;
        return true;
    }
    return std::nullopt;
}

std::optional<bool> Sop1Lowering::route_bitset() {
    if (in.opcode == 0x1b || in.opcode == 0x1d) {
        // s_bitset{0,1}_b32 is an in-place scalar read/modify/write. The encoded source is
        // the bit index while SDST supplies both the old value and destination. Astro's
        // world-map kernel uses `s_bitset1_b32 s5,31` in a resource-table address path;
        // Plucky's post-Desk transition uses `s_bitset0_b32 vcc_hi,31`.
        if (in.dst.value == 126 || in.dst.value == 127) {
            ok = false; return true;
        }
        uint32_t old_value = 0;
        auto current = rs.sreg.find(in.dst.value);
        if (current != rs.sreg.end()) {
            old_value = current->second;
        } else {
            auto input = rs.sreg_input.find(in.dst.value);
            if (input == rs.sreg_input.end()) { ok = false; return true; }
            old_value = input->second;
        }
        const uint32_t result =
            emit_bitset_b32(b, old_value, [&] { return val(in.src[0]); }, in.opcode == 0x1d);
        if (!ok) return true;
        rs.sreg[in.dst.value] = result;
        rs.sreg_srt.erase(in.dst.value);
        rs.sreg_bool.erase(in.dst.value);
        rs.sreg_bool_narrowed.erase(in.dst.value);
        rs.sreg_bool_b32.erase(in.dst.value);
        return true;
    }
    return std::nullopt;
}

// A pair can be a number, a lane mask, or both, and each side it has is updated. Onimusha takes the
// lanes of a mask one at a time: `s_ff1_i32_b64 s8, s[6:7]; s_bitset0_b64 s[6:7], s8`.
std::optional<bool> Sop1Lowering::route_bitset_b64() {
    if (in.opcode != kSop1OpcodeBitset0B64 && in.opcode != kSop1OpcodeBitset1B64)
        return std::nullopt;
    const int pair = in.dst.value;
    if (pair > 106) {   // EXEC, or a pair across the end of VCC
        ok = false;
        return true;
    }
    const bool set = in.opcode == kSop1OpcodeBitset1B64;
    const auto word_of = [&](int reg) -> uint32_t {
        if (const auto now = rs.sreg.find(reg); now != rs.sreg.end()) return now->second;
        const auto launch = rs.sreg_input.find(reg);
        return launch != rs.sreg_input.end() ? launch->second : 0;
    };
    const uint32_t low = word_of(pair), high = word_of(pair + 1);
    const bool numeric = low && high;
    uint32_t mask = 0;
    if (pair == 106)
        mask = rs.vcc;
    else if (const auto saved = rs.sreg_bool.find(pair); saved != rs.sreg_bool.end())
        mask = saved->second;
    if (mask && (b.wave_size != 64 || rs.sreg_bool_b32.contains(pair))) mask = 0;
    // An ordinary vertex shader does not know its lane.
    const bool lane_unknown = mask && b.is_vertex && !b.ngg_one_lane;
    const uint32_t bit = val(in.src[0]);
    if (!ok || lane_unknown || (!mask && !numeric)) {
        ok = false;
        return true;
    }
    if (mask) {
        const uint32_t lane = b.ngg_one_lane                 ? b.uconst(0)
                              : b.native_subgroup_size == 64 ? b.subgroup_local_id()
                                                             : b.guest_lane_id();
        const uint32_t named = b.ucmp(Op_IEqual, b.ibin(Op_BitwiseAnd, lane, b.uconst(63)),
                                      b.ibin(Op_BitwiseAnd, bit, b.uconst(63)));
        mask = set ? b.lor(mask, named) : b.land(mask, b.logical_not(named));
        mask_write_clobbers_pair(rs, pair);
        rs.sreg_bool[pair] = mask;
        rs.sreg_bool_narrowed[pair] = true;
        if (pair == 106) rs.vcc = mask;
    }
    if (numeric) {
        rs.sreg[pair] = emit_bitset_b64_word(b, low, bit, 0, set);
        rs.sreg[pair + 1] = emit_bitset_b64_word(b, high, bit, 1, set);
        rs.sreg_srt.erase(pair);
        rs.sreg_srt.erase(pair + 1);
        if (!mask) retire_data_only_b64_mask(rs, pair);
    }
    return true;
}

std::optional<bool> Sop1Lowering::route_brev_exec_lo_wave32() {
    if (b.is_compute && b.wave_size == 32 && in.dst.value == 126 &&
        in.opcode == kSop1OpcodeBrevB32) {
        const auto scalar_data_operand = [&](const Operand& source) {
            switch (source.kind) {
                case OperandKind::InlineInt:
                case OperandKind::InlineFloat:
                case OperandKind::Literal:
                    return true;
                case OperandKind::SGPR:
                    return rs.sreg.contains(source.value) ||
                        rs.sreg_input.contains(source.value);
                case OperandKind::Special:
                    if (source.value == 125) return true; // SGPR_NULL
                    if (source.value == 253) return rs.scc != 0;
                    return source.value >= 106 && source.value <= 124 &&
                        rs.sreg.contains(source.value);
                default:
                    return false;
            }
        };
        if (!scalar_data_operand(in.src[0])) { ok = false; return true; }
        // A scalar BREV result written to physical EXEC_LO is still the complete Wave32
        // execution mask. GTA V reverses inline -16 (0xfffffff0) into 0x0fffffff, enabling
        // lanes 0..27. Select the exact result bit per invocation; S_BREV_B32 leaves SCC.
        const uint32_t result = b.iun(Op_BitReverse, val(in.src[0]));
        if (!ok) return true;
        const uint32_t lane = b.ibin(
            Op_BitwiseAnd, b.guest_lane_id(), b.uconst(31));
        const uint32_t bit = b.ibin(
            Op_BitwiseAnd,
            b.ibin(Op_ShiftRightLogical, result, lane), b.uconst(1));
        rs.exec = b.ucmp(Op_INotEqual, bit, b.uconst(0));
        rs.exec_narrowed = true;
        rs.sreg.erase(126);
        rs.sreg_srt.erase(126);
        return true;
    }
    return std::nullopt;
}

std::optional<bool> Sop1Lowering::route_bitreplicate_b64_b32() {
    if (in.opcode == kSop1OpcodeBitreplicateB64B32) { // 0x3b: s_bitreplicate_b64_b32
        const uint32_t a = val(in.src[0]);
        if (!ok) return true;
        const int dst = in.dst.value;
        const auto* value_def = find_scalar_integer64_value_op(in.fmt, in.opcode);
        if (!value_def) {
            ok = false;
            return true;
        }
        const auto words =
            emit_scalar_integer64_value(b, *value_def, [&](Scalar64Source) { return a; });
        const uint32_t lo = words.first, hi = words.second;
        rs.sreg_written.insert(dst);
        rs.sreg_written.insert(dst + 1);
        rs.sreg_srt.erase(dst); rs.sreg_srt.erase(dst + 1);
        rs.sreg_bool.erase(dst); rs.sreg_bool.erase(dst + 1);
        rs.sreg_bool_narrowed.erase(dst); rs.sreg_bool_narrowed.erase(dst + 1);
        rs.sreg_bool_b32.erase(dst); rs.sreg_bool_b32.erase(dst + 1);
        rs.sreg_entry_m0.erase(dst); rs.sreg_entry_m0.erase(dst + 1);

        const uint32_t lane = b.ibin(Op_BitwiseAnd, b.guest_lane_id(), b.uconst(63u));
        const uint32_t src_bit_index = b.ibin(Op_ShiftRightLogical, lane, b.uconst(1u));
        const uint32_t bit = b.ibin(
            Op_BitwiseAnd,
            b.ibin(Op_ShiftRightLogical, a, src_bit_index),
            b.uconst(1u));
        const uint32_t as_bool = b.ucmp(Op_INotEqual, bit, b.uconst(0u));
        if (dst == 126 || dst == 127) {
            rs.exec = as_bool;
            rs.exec_narrowed = true;
            rs.sreg.erase(126);
            rs.sreg.erase(127);
        } else if (dst == 106 || dst == 107) {
            rs.vcc = as_bool;
            rs.sreg[dst] = lo;
            rs.sreg[dst + 1] = hi;
        } else {
            rs.sreg[dst] = lo;
            rs.sreg[dst + 1] = hi;
        }
        // s_bitreplicate_b64_b32 leaves SCC unmodified per ISA.
        return true;
    }
    return std::nullopt;
}

std::optional<bool> Sop1Lowering::route_reject_exec_half_data() {
    // A 32-bit scalar DATA write into an EXEC half would leave the live per-lane mask
    // (rs.exec) stale — hardware updates EXEC (and EXECZ) immediately. No exercised title
    // writes EXEC halves via b32 scalar ops (wave64 compilers use the b64 forms), so
    // reject rather than model it. VCC_LO/HI (106/107) and M0 stay accepted as the
    // documented data-scratch round-trip (NGG preamble s_bfe_u32 vcc_lo, DOLL M0 moves).
    if (in.dst.value == 126 || in.dst.value == 127) { ok = false; return true; }
    return std::nullopt;
}

std::optional<bool> Sop1Lowering::route_entry_m0_save() {
    // #3133, the M0 entry-value round trip. Compiled code borrows M0 as scratch: it saves
    // the driver's entry value, overwrites M0 with the LDS base it wants, uses it, and puts
    // the original back.
    //
    //     s_mov_b32 s0, m0 | s_movk_i32 m0, 0 | ds_... | s_mov_b32 m0, s0
    //
    // Stray's `0x300c010000` -- a full-screen fragment pass -- does exactly that twice, and
    // the SAVE was an unresolved operand, so the whole stage failed and every draw bound to
    // it was discarded.
    //
    // Both halves are modelled as an OPAQUE TOKEN, never as a number. The save marks the
    // destination as holding entry-M0 and leaves it with no `sreg` value, so arithmetic on
    // it, a V_WRITELANE scalar source, an LDS index -- every consumer that is not the
    // restore -- still rejects exactly as an untracked read does. The restore consumes the
    // token and returns M0 to UNTRACKED, which is the state the movrel / ADDTID /
    // ds_append guards require and check for. No value is invented at any point, so there
    // is no "is zero the right constant" question and no way for a fabricated word to leak
    // into the data domain through a copy.
    //
    // The DESTINATION is gated as tightly as the source. `in.dst.value` is the raw SOP1 DST
    // field (`sgpr(w >> 16)`, 0..127), so it also names VCC_LO/HI (106/107), ttmp0..15
    // (108..123), M0 itself (124) and SGPR_NULL (125). Only an ordinary SGPR may hold the
    // token: those Special words are read back through the `OperandKind::Special` arm of
    // `operand_bits`, which never consults `sreg_entry_m0`, so tokenising one of them would
    // be worse than doing nothing. `s_mov_b32 vcc_lo, m0` is the case that bites -- the arm
    // erases `rs.sreg[106]` but not `rs.vcc`, and a later data read of VCC_LO then
    // materialises the STALE BALLOT as if it were entry-M0. Anything above s105 falls
    // through to the ordinary path below, where an untracked M0 source rejects loudly, i.e.
    // exactly the behaviour that predates this arm. (EXEC, 126/127, already rejected above.)
    // A copy of a token is the same token: compilers move the saved M0 between registers.
    const bool saves_m0 = in.opcode == 0x03 && in.dst.value <= 105 &&
                          in.src[0].kind == OperandKind::Special && in.src[0].value == 124 &&
                          !rs.sreg.contains(124);
    if (saves_m0 || (copies_scalar_word(in) && entry_m0_live(rs, in.src[0].value))) {
        rs.sreg.erase(in.dst.value);
        rs.sreg_entry_m0.insert(in.dst.value);
        rs.sreg_srt.erase(in.dst.value);
        rs.sreg_bool.erase(in.dst.value);
        rs.sreg_bool_narrowed.erase(in.dst.value);
        rs.sreg_bool_b32.erase(in.dst.value);
        rs.sreg_written.insert(in.dst.value);
        return true;
    }
    return std::nullopt;
}

std::optional<bool> Sop1Lowering::route_entry_m0_restore() {
    if (in.opcode == 0x03 && in.dst.value == 124 &&
        in.src[0].kind == OperandKind::SGPR &&
        rs.sreg_entry_m0.contains(in.src[0].value) &&
        !rs.sreg.contains(in.src[0].value)) {
        rs.sreg.erase(124);                 // M0 is untracked again, as it was at entry
        rs.sreg_entry_m0.erase(124);
        return true;
    }
    return std::nullopt;
}

} // namespace prosper::gpu::ir
