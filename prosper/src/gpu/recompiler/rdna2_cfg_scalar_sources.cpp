#include "gpu/recompiler/rdna2_loop_blanket_words.hpp"
#include "gpu/recompiler/rdna2_relative_bank_source.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
// Existing scalar input-mark propagation and saved-mask snapshots.
#include "gpu/recompiler/rdna2_cfg_scalar_sources.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_loaded_arbitrary.hpp"
#include "gpu/recompiler/rdna2_scalar_exec_scopes.hpp"
#include "gpu/recompiler/ir/lower/vop1_fragment_readfirst.hpp"
#include <algorithm>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {
void scalar_source_word_marks(const RegState& rs, ScalarSourceMarks& marks, int& r) {
    if (const auto* scope = current_scalar_exec_scope(rs, r)) {
        union_operand_marks(marks, *scope);
        return;
    }
    if (sreg_word_blanket_only(rs, r) && sreg_word_may_be_fabricated(rs, r)) {
        // CONFIDENCE: HIGH -- a loop assumption covers the whole word, so it restricts no EXEC
        // confinement of the other operands: like a soft vector word it only adds its roots, which
        // the back edge checks (#5193 companion rule). A counter added to a word that is defined in
        // this EXEC is defined in this EXEC.
        ScalarSourceMarks assumed;
        assumed.placeholder = true;
        assumed.memory = rs.sreg_memory_pattern.contains(r);
        assumed.blanket_roots = rs.sreg_loop_blanket.at(r);
        union_operand_marks(marks, assumed);
        return;
    }
    if (sreg_word_may_be_fabricated(rs, r)) {
        // A scalar word is unconfined: it may be absent in every lane, so no EXEC confinement
        // survives it. Nor is it a never-loaded VGPR: scalar data stays hard under #5174 and #5185.
        marks.placeholder = marks.hard = true;
        marks.outside_exec = 0;
        marks.arbitrary = false;
    }
    marks.memory = marks.memory || rs.sreg_memory_pattern.contains(r);
}

// A register operand that is held as a whole lane mask, with no number beside it. A Wave64 mask
// operation or mask compare consumes one such Bool per lane (route_b64_mask_compare), so its SCC
// needs the mask, not the halves nobody can read.
bool whole_lane_mask_operand(const RegState& rs, const Rdna2Inst& in, uint32_t k) {
    const Operand& o = in.src[k];
    if (rs.vector_wave_size != 64 || scalar_source_mark_words(in, k, 64) != 2) return false;
    if (rs.sreg.contains(o.value) || rs.sreg.contains(o.value + 1)) return false;
    if (rs.sreg_merge_placeholder.contains(o.value) ||
        rs.sreg_merge_placeholder.contains(o.value + 1))
        return false;
    if (o.kind == OperandKind::Special) return o.value == 106 && rs.vcc;
    const auto mask = rs.sreg_bool.find(o.value);
    return o.kind == OperandKind::SGPR && mask != rs.sreg_bool.end() && mask->second != 0 &&
           !rs.sreg_bool_b32.contains(o.value);
}

// CONFIDENCE: HIGH -- the 64-bit bit counts and scans give one number from the whole mask. With no
// number beside the mask the lowering has nothing else to read, so what the halves would hold does
// not matter. (Resident Evil Village and GTA V: s_ff1_i32_b64 of a saved EXEC picks a group's lane.)
bool scans_whole_lane_mask(const RegState& rs, const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOP1 &&
           (in.opcode == kSop1OpcodeFf1I32B64 || in.opcode == kSop1OpcodeBcnt1I32B64) &&
           whole_lane_mask_operand(rs, in, 0);
}

// What an SCC written by `in` depends on.
ScalarSourceMarks scalar_condition_source_marks(const RegState& rs, const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::SOP1 && in.fmt != Rdna2Format::SOP2 && in.fmt != Rdna2Format::SOPC)
        return scalar_source_marks(rs, in);
    // An operand that reads no register has no marks to add.
    Rdna2Inst numbers = in;
    for (uint32_t k = 0; k < in.n_src && k < 3; ++k)
        if (whole_lane_mask_operand(rs, in, k)) {
            numbers.src[k].kind = OperandKind::InlineInt;
            numbers.src[k].value = 0;
        }
    return scalar_source_marks(rs, numbers);
}
}   // namespace

// The input marks of one instruction (#4706; RegState::sreg_merge_placeholder).
ScalarSourceMarks scalar_source_marks(const RegState& rs, const Rdna2Inst& in) {
    ScalarSourceMarks marks = vector_source_marks(rs, in);
    if (scans_whole_lane_mask(rs, in)) return marks;
    const auto word = [&](int r) { scalar_source_word_marks(rs, marks, r); };
    if (in.fmt == Rdna2Format::SMEM || in.fmt == Rdna2Format::MUBUF ||
        in.fmt == Rdna2Format::MTBUF || in.fmt == Rdna2Format::MIMG ||
        in.fmt == Rdna2Format::FLAT) {   // load addresses are not the loaded data
        marks.memory = true;
        return marks;
    }
    // CONFIDENCE: HIGH -- V_READFIRSTLANE takes a lane that EXEC has on, if there is one (ISA 70648
    // 12.8). A word defined in all of those is then a defined number, whatever the other lanes hold.
    // With no lane on it reads lane 0, so this asks for an EXEC that is never empty.
    const bool never_empty = (rs.populated_exec && exec_within(rs, rs.populated_exec, rs.exec)) ||
                             (rs.active_lane_reads && rs.active_lane_reads->contains(in.pc));
    if (in.fmt == Rdna2Format::VOP1 && in.opcode == 0x02 && marks.hard && never_empty &&
        vector_word_defined_in_exec(rs, marks, rs.exec)) {
        ScalarSourceMarks defined;
        // The source's own marks may say what these lanes alone owe; `marks` is a union without that.
        const auto word = rs.vreg_source_marks.find(in.src[0].value);
        defined.blanket_roots = source_roots_in_exec(
            rs, word != rs.vreg_source_marks.end() ? word->second : marks, rs.exec);
        std::erase_if(defined.blanket_roots, arbitrary_outside_root);
        defined.placeholder = !defined.blanket_roots.empty();
        defined.memory = marks.memory;
        marks = std::move(defined);
    }
    const bool lane_read = in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360;
    if (lane_read) marks = vector_lane_read_marks(rs, in);
    // Numeric SCC copies must retain the current condition's missing-input mark, including
    // WRITELANE's data role before its early return. Loaded data remains separate from addresses.
    if (scalar_reads_scc(in) && (!rs.scc || rs.scc_merge_placeholder)) {
        ScalarSourceMarks condition;
        condition.placeholder = true;
        condition.hard = !rs.scc || rs.scc_loop_blanket.empty();
        condition.blanket_roots = rs.scc_loop_blanket;
        union_operand_marks(marks, condition);
    }
    if (in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x360 || in.opcode == 0x361)) {
        // A dynamic selector is a numeric input too. Its storage value does not prove which
        // peer a READLANE consumes or which peer a WRITELANE replaces.
        if (in.src[1].kind == OperandKind::SGPR ||
            (in.src[1].kind == OperandKind::Special && in.src[1].value <= 124))
            word(in.src[1].value);
        if (!lane_read && (in.src[0].kind == OperandKind::SGPR ||
                           (in.src[0].kind == OperandKind::Special && in.src[0].value <= 124))) {
            word(in.src[0].value);   // v_writelane's data word
        }
        return marks;
    }
    for (uint32_t k = 0; k < in.n_src && k < 3; ++k) {
        const Operand& o = in.src[k];
        // Every register whose marks propagation can set: SGPRs, and the special data words VCC,
        // ttmp0-15 and M0 (106-124).
        const bool scalar = o.kind == OperandKind::SGPR ||
                            (o.kind == OperandKind::Special && o.value >= 106 && o.value <= 124);
        if (!scalar) continue;
        // CNDMASK and carry-in lane masks consume the current Bool domain, not the saved mask's
        // physical scalar halves. A fresh predicate can be genuine while those halves cannot
        // be reconstructed. Retain actual merge poison and DATA roles; map membership alone
        // must not authenticate an absent, relayed or numerically overwritten mask.
        if (valu_lane_mask_source(in, k) && o.kind == OperandKind::SGPR && o.value >= 0 &&
            o.value <= 105) {
            const auto mask = rs.sreg_bool.find(o.value);
            const uint32_t mask_words = rs.sreg_bool_b32.contains(o.value) ? 1u : 2u;
            bool genuine = mask != rs.sreg_bool.end() && mask->second;
            for (uint32_t w = 0; w < mask_words; ++w) {
                const int reg = o.value + static_cast<int>(w);
                genuine = genuine && !rs.sreg_merge_placeholder.contains(reg);
                marks.memory = marks.memory || rs.sreg_memory_pattern.contains(reg);
            }
            if (genuine) continue;
        }
        // A Wave32 lane mask is one SGPR (#5202), VCC_LO excepted (scalar_source_mark_words).
        uint32_t width = scalar_source_mark_words(in, k, rs.vector_wave_size);
        if (width == 0 || width == UINT32_MAX) width = 2;   // unknown: both words of a pair
        if (width > 2) width = static_cast<uint32_t>(std::max(0, 125 - o.value));   // a range
        for (uint32_t w = 0; w < width; ++w) word(o.value + static_cast<int>(w));
    }
    // A read-modify-write keeps the destination's old bits (s_bitset*, s_cmov*, s_addk, ...).
    const uint32_t implicit = scalar_implicit_destination_read_width(in);
    for (uint32_t w = 0; w < implicit; ++w) word(in.dst.value + static_cast<int>(w));
    return marks;
}

SavedB64MaskSnapshot snapshot_saved_b64_masks(const RegState& rs, const Rdna2Inst& in) {
    SavedB64MaskSnapshot snapshot;
    snapshot.vcc = rs.vcc;
    snapshot.source_marks = scalar_source_marks(rs, in);
    snapshot.condition_marks = scalar_condition_source_marks(rs, in);
    // The widest write form is deliberate: this set only FILTERS what record_scalar_write may
    // expire, and that function applies its own exact `effective_width`, so an extra candidate root
    // here can never widen the erase set.
    for_each_scalar_write(
        in,
        [&](int base, uint32_t width) {
            for (uint32_t word = 0; word < width; ++word) {
                const int root = base + static_cast<int>(word);
                for (int candidate : {root - 1, root}) {
                    if (candidate < 0 || candidate > 105 || rs.sreg_bool_b32.contains(candidate))
                        continue;
                    const auto mask = rs.sreg_bool.find(candidate);
                    if (mask != rs.sreg_bool.end())
                        snapshot.entries.emplace_back(candidate, mask->second);
                }
            }
        },
        /*wave32_one_word_masks*/ false);
    return snapshot;
}

// Explicit emission-domain snapshot: host load_state reconstruction is not an architectural write.
SavedB64MaskSnapshot snapshot_saved_b64_masks(SpirvCompute& b, const RegState& rs,
                                              const Rdna2Inst& in) {
    auto snapshot = snapshot_saved_b64_masks(rs, in);
    note_placeholder_resources(b, rs, in);
    snapshot.scalar_first_lane_agrees = scalar_scope_first_lane_agrees(b, rs, in);
    snapshot.scalar_local_index_waterfall = scalar_scope_local_index_waterfall(b, in);
    snapshot.scalar_broadcast = in.fmt == Rdna2Format::VOP1 && rdna2_lane_read_writes_sgpr(in) &&
                                ir::native_fragment_takes_first_lane(b, in.pc);
    // The smallest word of a wave is known for an empty EXEC too (all ones), so nothing but the
    // loop assumptions behind the enabled lanes stays on it.
    if (auto& marks = snapshot.source_marks; b.wave_minimum_pcs.contains(in.pc) &&
                                             marks.placeholder && snapshot.scalar_broadcast &&
                                             vector_word_defined_in_exec(rs, marks, rs.exec)) {
        ScalarSourceMarks minimum;
        minimum.blanket_roots = source_roots_in_exec(rs, marks, rs.exec);
        minimum.placeholder = !minimum.blanket_roots.empty();
        minimum.memory = marks.memory;
        marks = std::move(minimum);
    }
    note_memory_address(b, rs, in, snapshot.source_marks);   // #5193, before the roots are cleared
    note_placeholder_memory_contract(b, rs, in, snapshot.source_marks);
    if (in.fmt == Rdna2Format::FLAT || in.fmt == Rdna2Format::MUBUF ||
        in.fmt == Rdna2Format::MTBUF) {
        // Address assumptions are read before an aliasing write. Keep them on the loaded value:
        // a weak back edge makes it arbitrary, so a later strong address consumer must charge
        // these same roots rather than treating the loaded value as unconditional DATA (#5204).
        auto& roots = snapshot.source_marks.blanket_roots;
        b.loop_blanket_roots_read.insert(roots.begin(), roots.end());
        // Scalar roots cannot hold weakly; retire their address-only dependencies as before.
        std::erase_if(roots, [](uint64_t root) {
            return !vector_blanket_word(static_cast<int>(root & 0xffffu));
        });
        if (!roots.empty()) snapshot.source_marks.placeholder = true;
    }
    if (in.fmt == Rdna2Format::VOP1 && in.opcode == 0x43) {
        if (auto proof = relative_bank_source_proof(b, rs, in)) {
            snapshot.source_marks = std::move(proof->source);
            snapshot.relative_bank_publication = proof->publication;
        } else {
            snapshot.source_marks = vector_relative_source_marks(b, rs, in);
        }
    }
    snapshot.portable_numeric_replacement = ordinary_portable_wave64_masks(b);
    return snapshot;
}

}   // namespace prosper::gpu
