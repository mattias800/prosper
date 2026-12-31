#include "gpu/recompiler/rdna2_loop_blanket_words.hpp"
#include "gpu/recompiler/rdna2_relative_vgpr_source.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_scalar_exec_scopes.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/recompiler/rdna2_current_word_roots.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"
#include "gpu/recompiler/ir/cfg/exec_value_census.hpp"
#include "gpu/recompiler/ir/cfg/exec_relation_consumer.hpp"

#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include "gpu/recompiler/rdna2_predicate_operand_roots.hpp"
#include "gpu/recompiler/rdna2_loaded_arbitrary.hpp"
#include "gpu/recompiler/rdna2_native_image_results.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"
#include "gpu/recompiler/rdna2_relative_bank_source.hpp"

#include "gpu/recompiler/rdna2_vector_word_trace.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <optional>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {

// True when each result lane depends only on that same lane's sources and old word: no DPP,
// no cross-lane permute, no lane-selecting write, no relative destination, no LDS exchange.
// Accumulators (VOP2/VOP3 mac/fmac) qualify: they read the old destination, but only their own
// lane's. SDWA field-select qualifies for the same reason. Memory result marks do not
// authenticate their addresses; their dedicated source proofs must grant confinement.
// The opcode half of the answer is the effects table's (#5143: this used to be "VOP3 below
// 0x300", which left v_add3_u32 and every other VOP3-only lane-wise operation out).
bool lane_mapped_vector_write(const Rdna2Inst& in) {
    return !in.has_dpp && rdna2_valu_lane_mapped(in.fmt, in.opcode) == Rdna2Answer::Yes;
}

// True only for plain lane-mapped arithmetic without SDWA partial destinations: DPP and
// unmodeled SDWA/DPP forms (has_modifier) may move a value across lanes or preserve bits.
bool lane_wise_vector_op(const Rdna2Inst& in) {
    return !in.has_modifier && lane_mapped_vector_write(in);
}

// True when a lane-wise form writes the complete 32-bit word of every lane it executes: no
// partial destination, no preserved old bits (vector_write_depends_on_old_word, with EXEC treated
// as full so only the form's own dependence counts), and not an indexed relative write.
bool complete_full_word_write(const Rdna2Inst& in) {
    // A plain buffer load writes each active lane's dwords (out-of-range lanes return zero); a TFE
    // form also writes a status word, which is not modelled here, so it is not complete.
    if (in.fmt == Rdna2Format::MUBUF) return rdna2_tfe_status_vgpr(in) < 0;
    // CONFIDENCE: HIGH -- a completed ordinary image reader writes every selected result dword
    // in every active lane. Its predication preserves only lanes outside EXEC, not destination
    // bits inside EXEC. Empty DMASK has only a conservative storage inventory and assigns no
    // result words. Atomics, packed results and status-bearing forms retain their old proof.
    if (in.fmt == Rdna2Format::MIMG)
        return in.mimg_dmask != 0 && !rdna2_instruction_may_write_memory(in) && !in.mimg_d16 &&
               !in.mimg_tfe && !in.mimg_lwe;
    // A DWORD SDWA destination still replaces all 32 bits, but an accumulator still needs its
    // old destination. Apply the shared old-word check below even for a full SDWA destination.
    if (!lane_wise_vector_op(in) || (in.has_sdwa && in.sdwa_dst_sel != 6)) return false;
    return !vector_write_depends_on_old_word(in, /*full_exec=*/true);
}

// True for the ordinary memory reads, beyond the buffer loads complete_full_word_write already
// names, whose admitted lowering writes every result dword in each EXEC lane from that lane's own
// address and predicates only inactive lanes back to the old word (rdna2_emit_alu.cpp): the plain
// LDS reads, the typed buffer loads that share the untyped format-load path, and
// ds_read_addtid_b32. Their address inputs are the source marks, as for a buffer load; ADDTID's
// only address input is M0, which vector_source_marks checks (#5183). GDS, swizzle, bpermute,
// append/consume, ds_write_addtid, D16 packing and TFE status writes are excluded: their result
// depends on other lanes, on state these marks do not describe, or keeps part of the old word.
bool memory_read_completes_active_word(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::MTBUF) return in.opcode <= 0x03 && !in.mtbuf_tfe;
    if (in.fmt != Rdna2Format::DS || in.ds_gds) return false;
    switch (in.opcode) {
        case 0x36:   // ds_read_b32
        case 0x37:   // ds_read2_b32
        case 0x38:   // ds_read2st64_b32
        case 0x76:   // ds_read_b64
        case 0x77:   // ds_read2_b64
        case 0x78:   // ds_read2st64_b64
        case 0xfe:   // ds_read_b96
        case 0xff:   // ds_read_b128
        // CONFIDENCE: HIGH -- ds_read_addtid_b32 (RDNA2 ISA 70648 DS, 0xB1) reads one dword per
        // EXEC lane at LDS_BASE + offset + M0[15:0] + TID*4: the lane's own id, no VGPR address
        // and no other lane's data. It has no D16, TFE or multi-dword form. The compute lowering
        // loads that address per active lane; the graphics spill model returns the slot the
        // matching ds_write_addtid stored under the same M0 value. Both predicate inactive lanes
        // back to the old word (rdna2_emit_alu.cpp). Kena cs 0x5008e80000 pc1248/pc1260 (#5183).
        case 0xb1: return true;
        default: return false;
    }
}

// True for a QUAD_PERM form that writes every active lane's whole word from defined values. SRC0
// comes from a lane of the same quad, and BOUND_CTRL supplies zero when that lane is switched off
// (dpp_quad_source_mask), so SRC0 only has to be defined in the lanes that EXEC has on. The other
// sources are the lane's own words.
// CONFIDENCE: HIGH -- ISA 70648 DPP16 (DPP_CTRL 0..0xff, BC=1). GTA V takes its texture gradients
// this way under a narrowed EXEC. It needs all four invocations of the quad to run the read: one
// that was discarded or left the loop supplies an undefined word (#5573).
bool quad_perm_completes_active_word(const RegState& rs, const Rdna2Inst& in) {
    if (!in.has_dpp || in.has_sdwa || in.dpp_ctrl > 0xffu || !in.dpp_bound_ctrl ||
        (in.fmt != Rdna2Format::VOP1 && in.fmt != Rdna2Format::VOP2) ||
        in.src[0].kind != OperandKind::VGPR ||
        rdna2_valu_lane_mapped(in.fmt, in.opcode) != Rdna2Answer::Yes ||
        vector_write_depends_on_old_word(in, /*full_exec=*/true))
        return false;
    for (uint32_t word = 0; word < vector_provenance_source_span(in, 0); ++word) {
        const int reg = in.src[0].value + static_cast<int>(word);
        const auto value = rs.vreg.find(reg);
        const auto mark = rs.vreg_source_marks.find(reg);
        if (value == rs.vreg.end() || !value->second || rs.vgpr_lane_slots.contains(reg) ||
            rs.vgpr_lane_mask_slots.contains(reg) ||
            (mark != rs.vreg_source_marks.end() &&
             !vector_word_defined_in_exec(rs, mark->second, rs.exec)))
            return false;
    }
    return true;
}

}   // namespace

namespace {

bool exec_within_by_id(const RegState& rs, uint32_t reader, uint32_t owner) {
    // Every mask here holds the reader. The newest is asked first: its supersets are older, so a
    // chain is walked as before and a mask is seldom met twice.
    std::vector<uint32_t> open{reader};
    std::set<uint32_t> seen;
    while (!open.empty() && seen.size() < 64) {
        const uint32_t current = open.back();
        open.pop_back();
        if (current == 0 || !seen.insert(current).second) continue;
        if (current == owner) return true;
        if (const auto quads = rs.exec_whole_quads_of.find(current);
            quads != rs.exec_whole_quads_of.end())
            open.insert(open.end(), quads->second.begin(), quads->second.end());
        if (const auto also = rs.exec_also_subset_of.find(current);
            also != rs.exec_also_subset_of.end())
            open.insert(open.end(), also->second.begin(), also->second.end());
        if (const auto parent = rs.exec_subset_of.find(current); parent != rs.exec_subset_of.end())
            open.push_back(parent->second);
    }
    return false;
}

}   // namespace

bool exec_within(const RegState& rs, uint32_t reader, uint32_t owner) {
    const bool within = exec_within_by_id(rs, reader, owner);
    ir::cfg::exec_census_within(rs, reader, owner, within);   // step 7a shadow; observes only
    return ir::cfg::guarded_exec_within(reader, owner, within);
}

void record_exec_join(RegState& rs, uint32_t merged, uint32_t left, uint32_t right) {
    if (!merged || merged == left || merged == right) return;
    // CONFIDENCE: HIGH -- each lane of the phi takes one of the two values, so a mask that holds
    // both holds the phi. The walk starts at `left`, so the first hit is the narrowest on its chain.
    for (uint32_t owner = left, hop = 0; owner && hop < 64; ++hop) {
        if (exec_within(rs, right, owner)) {
            rs.exec_subset_of[merged] = owner;
            return;
        }
        const auto parent = rs.exec_subset_of.find(owner);
        owner = parent == rs.exec_subset_of.end() ? 0u : parent->second;
    }
}

namespace {

ir::cfg::ExecPartition exec_partition(const RegState& rs, uint32_t value) {
    ir::cfg::exec_census_complement(rs, value);
    const auto found = rs.exec_complement_in.find(value);
    const ir::cfg::ExecPartition by_id = found == rs.exec_complement_in.end()
                                             ? ir::cfg::ExecPartition{}
                                             : ir::cfg::ExecPartition{found->second};
    return ir::cfg::guarded_exec_complement(value, by_id);
}

// CONFIDENCE: MED -- the arbitrary property of a meet (#5185, decision on the issue): a meet
// is hard exactly when one of its inputs is. It is the same for the inputs one instruction reads
// in one lane and for one word arriving along two paths. Each lane of the result holds, on the
// path or in the operand it came from, a defined value or an arbitrary one, and a deterministic
// function of those is a value hardware could produce; a lane one path wrote from such values is
// no different from one it did not write. A soft input is a loop assumption, not an arbitrary
// value: its lanes are defined once its roots hold, so it adds no hard lane, and the result keeps
// those roots as the obligations of its defined lanes (#5193 companion rule; union_marks keeps
// them). A soft mark without roots proves nothing.
bool meet_arbitrary(const ScalarSourceMarks& a, const ScalarSourceMarks& b) {
    const auto arbitrary = [](const ScalarSourceMarks& m) {
        return m.placeholder && m.hard && m.arbitrary;
    };
    const auto no_hard_lane = [&](const ScalarSourceMarks& m) {
        return !m.placeholder || arbitrary(m) || (!m.hard && !m.blanket_roots.empty());
    };
    return (arbitrary(a) || arbitrary(b)) && no_hard_lane(a) && no_hard_lane(b);
}

// The lanes that have spilled on either path into a meet.
uint32_t meet_spilled_exec(const RegState* current, uint32_t a, uint32_t b) {
    if (a == b || !b) return a;
    if (!a) return b;
    constexpr uint32_t none = ScalarSourceMarks::kNoSpilledExec;
    if (a == none || b == none || !current) return none;
    if (exec_within(*current, a, b)) return a;
    return exec_within(*current, b, a) ? b : none;
}

void union_marks(ScalarSourceMarks& into, const ScalarSourceMarks& other,
                 const RegState* current = nullptr, bool explicit_sources = false,
                 bool cfg_join = false) {
    // An unchanged generation on both edges retains the same immutable view. Other meets
    // cannot borrow either side's narrower dependencies.
    const auto common_view = cfg_join && into.scoped_complete_word && other.scoped_complete_word &&
                                     into.outside_exec != 0 &&
                                     into.outside_exec == other.outside_exec &&
                                     into.current_roots == other.current_roots
                                 ? into.current_roots
                                 : nullptr;
    const uint32_t common_owner = into.outside_exec;
    into.current_roots.reset();
    const bool arbitrary = meet_arbitrary(into, other);
    // One side with its own proof inside the owner is enough to keep the two obligations apart. A
    // soft side counts too: its global roots are owed by the lanes outside, which a read under a
    // wider EXEC still reaches while the meet is arbitrary.
    const bool either_scoped = into.scoped_complete_word || other.scoped_complete_word;
    const uint32_t into_side = into.hard || into.scoped_complete_word ? into.outside_exec : 0u;
    const uint32_t other_side = other.hard || other.scoped_complete_word ? other.outside_exec : 0u;
    auto scoped = into.scoped_complete_word ? into.scoped_blanket_roots : into.blanket_roots;
    const auto& other_scoped =
        other.scoped_complete_word ? other.scoped_blanket_roots : other.blanket_roots;
    scoped.insert(other_scoped.begin(), other_scoped.end());
    if (into.placeholder && other.placeholder) {
        // CONFIDENCE: HIGH -- outside A union outside B is outside B when B is a proved
        // subset of A. Each subset fact is about two immutable EXEC SSA values, so it holds on
        // every path reaching them: current instruction sources and the structured merges that
        // pass their state use it. A merge that passes no state keeps the equality-only meet. An
        // owner defined on one arm only cannot match any reader after the merge, which sees a
        // phi instead.
        uint32_t owner = into_side == other_side ? into_side : 0u;
        if (!owner && current && into_side && other_side) {
            if (exec_within(*current, into_side, other_side))
                owner = into_side;
            else if (exec_within(*current, other_side, into_side))
                owner = other_side;
            // Two operands of one instruction, each known within a mask of its own. The lanes this
            // instruction runs in lie within both.
            else if (explicit_sources && exec_within(*current, current->exec, into_side) &&
                     exec_within(*current, current->exec, other_side))
                owner = current->exec;
        }
        // CONFIDENCE: HIGH -- a soft side with roots has a global proof that covers every lane:
        // its placeholder is only the loop-header assumption those blanket_roots name, which the
        // back edge checks (vector_word_defined_in_exec treats a soft mark the same way). It
        // therefore restricts no confined side's domain; it adds those global roots to the
        // obligation of that domain. Without this, a complete load or relay confined under a
        // narrowed EXEC lost its owner the first time it met an ordinary loop-carried word. A
        // soft mark without roots proves nothing and still vetoes the owner.
        // The soft side may have a proof of its own in a narrower EXEC beside that global one. When
        // the reader is outside that EXEC, the global one is the proof that serves it.
        const auto serves_reader = [&](uint32_t side) {
            return side && (!owner || (current && !exec_within(*current, current->exec, owner) &&
                                       exec_within(*current, current->exec, side)));
        };
        if (explicit_sources) {
            if (!other.hard && !other.blanket_roots.empty() && serves_reader(into_side)) {
                owner = into_side;
                scoped = into.scoped_complete_word ? into.scoped_blanket_roots : into.blanket_roots;
                scoped.insert(other.blanket_roots.begin(), other.blanket_roots.end());
            } else if (!into.hard && !into.blanket_roots.empty() && serves_reader(other_side)) {
                owner = other_side;
                scoped =
                    other.scoped_complete_word ? other.scoped_blanket_roots : other.blanket_roots;
                scoped.insert(into.blanket_roots.begin(), into.blanket_roots.end());
            }
        }
        into.outside_exec = owner;
    } else if (other.placeholder) {
        into.outside_exec = other_side;
    } else {
        into.outside_exec = into_side;
    }
    into.placeholder = into.placeholder || other.placeholder;
    into.memory = into.memory || other.memory;
    into.hard = into.hard || other.hard;
    into.spilled_exec = meet_spilled_exec(current, into.spilled_exec, other.spilled_exec);
    // CONFIDENCE: MED -- an unconfined hard result has no defined domain to owe a loop proof,
    // except an arbitrary one: each of its lanes is arbitrary or defined, and a defined lane still
    // owes the roots it was defined under. It keeps them, so a read through it stays checked at
    // the back edge (#5193; this used to drop them and clear the arbitrary property instead).
    if (into.hard && !into.outside_exec && !arbitrary)
        into.blanket_roots.clear();
    else
        into.blanket_roots.insert(other.blanket_roots.begin(), other.blanket_roots.end());
    // A complete writer can owe different roots inside and outside its owner. Retain both:
    // a later active read needs only the former, while an outside arbitrary read still owes
    // the old generation's global roots. Ordinary hard marks retain their existing domain.
    into.scoped_complete_word = into.outside_exec != 0 && (!into.hard || either_scoped);
    if (into.outside_exec) {
        if (into.hard && !either_scoped)
            into.blanket_roots = std::move(scoped);
        else if (into.scoped_complete_word)
            into.scoped_blanket_roots = std::move(scoped);
    }
    if (!into.scoped_complete_word) into.scoped_blanket_roots.clear();
    into.arbitrary = arbitrary && into.placeholder && into.hard;
    if (common_view && into.scoped_complete_word && into.outside_exec == common_owner)
        into.current_roots = common_view;
}

}   // namespace

const std::set<uint64_t>& source_roots_in_exec(const RegState& rs, const ScalarSourceMarks& marks,
                                               uint32_t exec) {
    if (const auto* current = current_word_roots(rs, marks, exec)) return *current;
    if (marks.scoped_complete_word && marks.outside_exec &&
        exec_within(rs, exec, marks.outside_exec))
        return marks.scoped_blanket_roots;
    return marks.blanket_roots;
}

namespace {

bool memory_result(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SMEM || in.fmt == Rdna2Format::MUBUF ||
           in.fmt == Rdna2Format::MTBUF || in.fmt == Rdna2Format::MIMG ||
           in.fmt == Rdna2Format::FLAT || in.fmt == Rdna2Format::DS;
}

ScalarSourceMarks vector_word(const RegState& rs, int reg) {
    const auto found = rs.vreg_source_marks.find(reg);
    return found == rs.vreg_source_marks.end() ? ScalarSourceMarks{} : found->second;
}

void set_word(VectorWordMarks& marks, int reg, ScalarSourceMarks source) {
    if (source.placeholder || source.memory)
        marks[reg] = std::move(source);
    else
        marks.erase(reg);
}

bool relative_constant_offset(const SpirvCompute& b, uint32_t value, uint32_t& offset) {
    if (b.uconst_literal(value, &offset)) return true;
    // A completed two-edge PHI of the same genuine constant has that exact value too. Pending
    // loop backedges have zero value/label placeholders and cannot certify an index here.
    for (std::size_t pc = 0; pc < b.code.size();) {
        const uint32_t words = b.code[pc] >> 16;
        if (!words || words > b.code.size() - pc) return false;
        if ((b.code[pc] & 0xffffu) == Op_Phi && words == 7 && b.code[pc + 1] == b.t_u32 &&
            b.code[pc + 2] == value && b.code[pc + 3] == b.code[pc + 5] && b.code[pc + 4] &&
            b.code[pc + 6] && b.code[pc + 4] != b.code[pc + 6])
            return b.uconst_literal(b.code[pc + 3], &offset);
        pc += words;
    }
    return false;
}

}   // namespace

bool vector_write_completes_active_word(const Rdna2Inst& in) {
    return complete_full_word_write(in) ||
           (in.fmt == Rdna2Format::FLAT && in.opcode >= 0x08 && in.opcode <= 0x0f &&
            !in.flat_lds && in.src[0].kind == OperandKind::VGPR && in.src[0].value >= 0 && in.src[0].value < 255 &&
            in.src[1].kind == OperandKind::Special && in.src[1].value == 125);
}

bool vector_read_completes_active_word(const Rdna2Inst& in) {
    return memory_read_completes_active_word(in);
}

void record_exec_select_subset(RegState& rs, uint32_t result, const Operand& first,
                               uint32_t first_mask, const Operand& second, uint32_t second_mask) {
    // CONFIDENCE: HIGH -- the result is one of the two masks, so it lies within a mask that contains
    // both. `s_cselect_b64 sX, exec, 0` (a loop's uniform exit test) is the usual form: the empty
    // mask is within any other.
    const auto empty = [](const Operand& o) {
        return o.kind == OperandKind::InlineInt && o.value == 0;
    };
    uint32_t parent = 0;
    if (empty(second) || exec_within(rs, second_mask, first_mask))
        parent = first_mask;
    else if (empty(first) || exec_within(rs, first_mask, second_mask))
        parent = second_mask;
    if (parent && result && result != parent) rs.exec_subset_of.try_emplace(result, parent);
}

void record_exec_equal(RegState& rs, uint32_t phi, uint32_t entry) {
    if (!phi || !entry || phi == entry) return;
    rs.exec_subset_of.try_emplace(phi, entry);
    rs.exec_also_subset_of[entry].insert(phi);
}

void record_exec_mask_subset(RegState& rs, uint32_t result, uint32_t left, uint32_t right,
                             uint32_t opcode, uint32_t previous_exec) {
    // CONFIDENCE: HIGH -- A&B is a subset of each operand; A&~B is a subset of A.
    // A mask that holds both A and B holds A|B.
    // These relations do not authenticate an operand or invent its missing physical words.
    uint32_t parent = 0;
    if (opcode == 0x0f)
        parent = right == previous_exec ? right : left;
    else if (opcode == 0x15)
        parent = left;
    else if (opcode == 0x11)
        record_exec_join(rs, result, left, right);
    if (parent && result && result != parent) rs.exec_subset_of[result] = parent;
    if (const uint32_t other = parent == left ? right : left; opcode == 0x0f && result && other &&
                                                              result != other && other != parent &&
                                                              !exec_within(rs, parent, other))
        rs.exec_also_subset_of[result].insert(other);
    // CONFIDENCE: HIGH -- when B is a proved subset of A, A&~B and B partition A: their union is
    // exactly A. An if/else lowering's second arm (S_ANDN2 EXEC, saved, EXEC) runs under this.
    if (opcode == 0x15 && result && result != left && result != right && left != right &&
        exec_within(rs, right, left))
        rs.exec_complement_in[result] = {left, right};
}

void seed_vector_word_definedness(RegState& rs, const std::vector<Rdna2Inst>& instructions,
                                  bool native_interpolation, uint32_t wave_size,
                                  const std::vector<LaunchVgpr>* launch, uint32_t allocated_vgprs) {
    // CONFIDENCE: HIGH -- operand_bits/vreg_old supply zero for absent ordinary VGPRs. That
    // placeholder is not a guest value. Seed before PHIs or dispatcher storage can hide absence;
    // later complete writers retire the mark, while preserved old bits/lanes retain it.
    const int highest = std::max(shader_max_vgpr(instructions),
                                 allocated_vgprs ? static_cast<int>(allocated_vgprs - 1) : -1);
    rs.vector_wave_size = wave_size;
    seed_placeholder_origins(rs, instructions, launch, native_interpolation);
    // Entry supplies no architectural SCC; bfalse is storage only. Every later writer is recorded
    // with what its own inputs were known to be (record_scalar_condition), so a condition computed
    // from a loop counter is as good as the counter.
    rs.track_scc_definition = true;
    rs.scc_merge_placeholder = true;
    rs.scc_loop_blanket.clear();
    rs.vector_full_exec = rs.exec && !rs.exec_narrowed;
    rs.vector_native_interpolation = native_interpolation;
    // CONFIDENCE: HIGH -- RDNA2 ISA 70648 loads only the PS input fields SPI_PS_INPUT_ENA enables
    // and the compute thread-id components TIDIG_COMP_CNT names; every other VGPR starts with
    // whatever an earlier wave left in the register file. A word the inventory lists as loaded
    // (supplied or not) has a real hardware value and stays an ordinary hard placeholder.
    std::set<int> loaded;
    if (launch)
        for (const auto& word : *launch)
            if (word.state != LaunchVgprState::Reserved) loaded.insert(static_cast<int>(word.vgpr));
    for (int reg = 0; reg <= highest; ++reg) {
        const auto value = rs.vreg.find(reg);
        if (value != rs.vreg.end() && value->second) continue;
        auto& mark = rs.vreg_source_marks[reg];
        mark.placeholder = mark.hard = true;
        mark.blanket_roots.clear();
        mark.arbitrary = launch && !loaded.contains(reg);
    }
    ir::analysis::seed_word_launch(rs, instructions, native_interpolation);
}

void union_source_marks(ScalarSourceMarks& into, const ScalarSourceMarks& other) {
    // EXEC confinement survives a join only when every placeholder side shares it. A clean side
    // contributes no placeholder lanes; a soft placeholder may sit in any lane.
    union_marks(into, other);
}

void union_operand_marks(ScalarSourceMarks& into, const ScalarSourceMarks& other) {
    // Operands of one instruction: a soft one (a loop assumption) adds its roots and leaves the
    // other's EXEC confinement alone, as for two vector operands (union_marks).
    union_marks(into, other, nullptr, true);
}

namespace {
// The condition of a V_CNDMASK_B32 as the value its lanes were selected with; 0 when it has none.
uint32_t select_condition(const RegState& rs, const Rdna2Inst& in) {
    const bool vop2 = in.fmt == Rdna2Format::VOP2 && in.opcode == 0x01;
    const bool vop3 = in.fmt == Rdna2Format::VOP3 && in.opcode == 0x101;
    if ((!vop2 && !vop3) || in.has_modifier || in.has_dpp) return 0;
    const int root = vop2 ? 106 : in.src[2].value;
    // VCC as its last writer left it: sreg_bool may still hold the mask of an earlier S_MOV.
    if (root == 106) return rs.sreg_bool_b32.contains(root) ? 0u : rs.vcc;
    const auto mask = rs.sreg_bool.find(root);
    return mask == rs.sreg_bool.end() ? 0u : mask->second;
}
}   // namespace

bool select_takes_known_word(const RegState& rs, const Rdna2Inst& in) {
    const uint32_t taken = select_condition(rs, in);
    if (!taken || in.src[1].kind != OperandKind::VGPR ||
        (in.src[0].kind == OperandKind::VGPR && in.src[0].value == in.src[1].value))
        return false;
    const auto value = rs.vreg.find(in.src[1].value);
    const auto marks = vector_word(rs, in.src[1].value);
    return value != rs.vreg.end() && value->second && marks.outside_exec &&
           exec_within(rs, taken, marks.outside_exec);
}

ScalarSourceMarks vector_source_marks(const RegState& rs, const Rdna2Inst& in) {
    ScalarSourceMarks marks;
    if (vector_write_leaves_old_word(in, rs.vector_native_interpolation) ||
        (rs.vector_native_interpolation && in.fmt == Rdna2Format::VINTRP))
        return marks;
    // Load addresses are not loaded data, but an unavailable address cannot produce genuine
    // loaded data. Capture that obligation before an overlapping destination replaces it.
    // MEMORY remains a separate classification, never proof that the address was supplied.
    if (memory_result(in)) {
        marks.memory = true;
        // Address inputs are charged separately, then folded in once below: a hard (unavailable)
        // input makes the whole result hard; an arbitrary VGPR address word may leave it
        // arbitrary (#5193); loop assumptions add their roots.
        bool hard_address = false, arbitrary_address = false;
        std::set<uint64_t> roots;
        const auto missing_address = [&] { hard_address = true; };
        const auto add_roots = [&](const std::set<uint64_t>& more) {
            roots.insert(more.begin(), more.end());
        };
        const auto address_word = [&](int reg) {
            const auto value = rs.vreg.find(reg);
            const auto source = vector_word(rs, reg);
            const bool defined = reg >= 0 && reg <= 255 &&
                                 vector_word_defined_in_exec(rs, source, rs.exec) &&
                                 value != rs.vreg.end() && value->second;
            ir::analysis::word_census_address(in, reg, source, defined);
            if (defined) {
                // A defined address reads its owner's lanes only (kArbitraryOutsideRootOffset).
                for (uint64_t root : source_roots_in_exec(rs, source, rs.exec))
                    if (!arbitrary_outside_root(root)) roots.insert(root);
            } else if (reg >= 0 && reg <= 255 && source.placeholder && source.hard &&
                       source.arbitrary) {
                // CONFIDENCE: MED -- #5193 (decision on the issue): this lane's address is a value
                // hardware could have held, so a bounded read there loads a value hardware could
                // have loaded. Its defined lanes still owe their roots.
                arbitrary_address = true;
                add_roots(source.blanket_roots);
            } else {
                missing_address();
            }
        };
        if (in.fmt == Rdna2Format::FLAT && in.src[0].kind == OperandKind::VGPR) {
            // The architectural FLAT/GLOBAL pointer is a pair even when a resolved window
            // lowers its offset using only the low word. A binding cannot supply either word.
            for (uint32_t word = 0; word < rdna2_vgpr_source_span(in, 0); ++word)
                address_word(in.src[0].value + static_cast<int>(word));
        } else if (in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF) {
            const uint32_t words = ((in.literal >> 12) & 1u) + ((in.literal >> 13) & 1u);
            for (uint32_t word = 0; word < words; ++word)
                address_word(in.src[0].value + static_cast<int>(word));
            const auto& offset = in.src[2];
            // SOFFSET consumes scalar DATA: VCC scratch, ttmp and M0 carry the same current
            // unavailable/relay/loop marks as ordinary SGPRs despite decoding as Special.
            const bool scalar_word =
                offset.kind == OperandKind::SGPR ||
                (offset.kind == OperandKind::Special && offset.value >= 106 && offset.value <= 124);
            if (scalar_word) {
                if (rs.unavailable_saved_mask_words.contains(offset.value)) {
                    missing_address();
                } else if (sreg_word_blanket_only(rs, offset.value)) {
                    add_roots(rs.sreg_loop_blanket.at(offset.value));
                } else {
                    // An untracked VCC word is materialized from the current mask only by the
                    // emitter's exact native-wave gate. Its Bool presence grants no DATA here.
                    const bool vcc_mask_word = offset.kind == OperandKind::Special &&
                                               offset.value <= 107 &&
                                               !rs.sreg.contains(offset.value);
                    if (sreg_word_may_be_fabricated(rs, offset.value) ||
                        (!vcc_mask_word && !b32_source_word_defined(rs, offset)))
                        missing_address();
                }
            } else if (offset.kind == OperandKind::Special && offset.value == 253) {
                if (!rs.scc || (rs.scc_merge_placeholder && rs.scc_loop_blanket.empty()))
                    missing_address();
                else if (rs.scc_merge_placeholder)
                    add_roots(rs.scc_loop_blanket);
            }
        }
        if (in.fmt == Rdna2Format::DS && in.opcode == 0xb1 && !in.ds_gds) {
            // CONFIDENCE: HIGH -- M0 is ADDTID's whole address input. A missing, fabricated or
            // saved-mask M0 cannot address genuine data (the emitter refuses only a missing
            // one); a loop-assumption M0 adds its roots, as an SOFFSET word does above (#5183).
            if (!rs.sreg.contains(124) || rs.unavailable_saved_mask_words.contains(124))
                missing_address();
            else if (sreg_word_blanket_only(rs, 124))
                add_roots(rs.sreg_loop_blanket.at(124));
            else if (sreg_word_may_be_fabricated(rs, 124))
                missing_address();
        }
        if (hard_address) {
            marks.placeholder = marks.hard = true;
        } else if (arbitrary_address) {
            // CONFIDENCE: MED -- #5193 conditions 1-3: a bounded, side-effect-free read through a
            // genuine resource; every address lane defined or arbitrary. Otherwise as hard as a
            // missing address.
            marks.placeholder = marks.hard = true;
            marks.arbitrary = arbitrary_read_form(in) && arbitrary_read_resource_genuine(rs, in);
            if (marks.arbitrary) marks.blanket_roots = std::move(roots);
        } else {
            marks.blanket_roots = std::move(roots);
        }
        if (in.fmt == Rdna2Format::DS && in.opcode == 0xb1 && !in.ds_gds) {
            // CONFIDENCE: HIGH -- the graphics lowering is a spill model: the reload returns the
            // word the matching ds_write_addtid stored under the same M0 value, so it carries that
            // word's provenance (the compute lowering reads real LDS and records no slot).
            if (const auto m0 = rs.sreg.find(124); m0 != rs.sreg.end()) {
                const auto slot = rs.lds_addtid_marks.find(
                    (static_cast<uint64_t>(m0->second) << 32) | in.literal);
                if (slot != rs.lds_addtid_marks.end()) union_marks(marks, slot->second);
                marks.spilled_exec = 0;   // the lowering answered it
            }
        }
        if (in.fmt != Rdna2Format::DS) return marks;
    }
    const bool taken_known = select_takes_known_word(rs, in);
    for (uint32_t source = 0; source < in.n_src; ++source)
        for (uint32_t word = 0; word < vector_provenance_source_span(in, source); ++word) {
            auto read = vector_word(rs, in.src[source].value + static_cast<int>(word));
            if (source == 1 && taken_known) {   // the lanes that take it owe what they found there
                const std::set<uint64_t> owed =
                    source_roots_in_exec(rs, read, select_condition(rs, in));
                read = {};
                read.placeholder = !owed.empty();
                read.blanket_roots = owed;
            }
            union_marks(marks, read, &rs, true);
        }
    // #5185 decided computed values; #5193 decided loaded ones. Buffer and typed-buffer reads were
    // charged above; a relocated GLOBAL read is admitted by note_memory_address, which holds the
    // relocation proof.
    // #5193: a plain LDS read at an address with arbitrary lanes (the union above) loads a value
    // hardware could have loaded there; note_memory_address bounds its index. Every other DS form,
    // including the LDS exchanges (swizzle, permute) and ADDTID's spill slots, stays hard.
    if (memory_result(in) && !(in.fmt == Rdna2Format::DS && arbitrary_read_form(in)))
        marks.arbitrary = false;
    // Relative indexing can select an absent word beyond the decoder's storage inventory. A
    // constant current M0 may refine this at the actual emission boundary; maps alone cannot.
    // That word may be a loaded-but-unsupplied input, so the result is hard (#5185).
    if (in.fmt == Rdna2Format::VOP1 && in.opcode == 0x43) {
        marks.placeholder = marks.hard = true;
        marks.arbitrary = false;
        marks.blanket_roots.clear();
    }
    return marks;
}

namespace {
// The marks of a slot spilled under a narrowed EXEC: `spilled` inside it, `held` outside.
ScalarSourceMarks narrowed_spill_marks(const RegState& rs, const ScalarSourceMarks& spilled,
                                       const ScalarSourceMarks* held, bool never_spilled) {
    if (held) {
        auto both = spilled;
        union_marks(both, *held, &rs);
        // The two proofs may cover domains that no single owner names. This EXEC's own lanes hold
        // the new word whatever the slot held, so keep the proof that a reader in them needs.
        if (vector_word_defined_in_exec(rs, both, rs.exec) ||
            !vector_word_defined_in_exec(rs, spilled, rs.exec))
            return both;
        // CONFIDENCE: HIGH -- the second arm of a partition, as for a VGPR write: EXEC = whole &
        // ~part, `held` misses no lane of part, and this spill completes the rest of whole. A loop
        // obligation on either side keeps the narrower answer below.
        const auto partition = exec_partition(rs, rs.exec);
        if (partition && held->hard && held->outside_exec &&
            exec_within(rs, partition->second, held->outside_exec) &&
            spilled.blanket_roots.empty() && held->blanket_roots.empty()) {
            both.outside_exec = partition->first;
            return both;
        }
    }
    // CONFIDENCE: HIGH -- the lanes outside never spilled on this path; the model still hands them
    // the spilled word, which is not what hardware's slot holds. Where no other access shares the
    // memory, what it holds is arbitrary.
    ScalarSourceMarks unwritten;
    unwritten.placeholder = unwritten.hard = true;
    unwritten.arbitrary = never_spilled && !held;
    unwritten.outside_exec = rs.exec;
    auto marks = spilled;
    union_marks(marks, unwritten, &rs);
    return marks;
}

// The lanes that have spilled once those of the current EXEC have, too: `held` had before.
uint32_t widened_spilled_exec(const RegState& rs, uint32_t held) {
    if (!held || held == ScalarSourceMarks::kNoSpilledExec) return held ? rs.exec : 0;
    if (exec_within(rs, rs.exec, held)) return held;
    // The second arm of a partition: EXEC = whole & ~part.
    const auto partition = exec_partition(rs, rs.exec);
    return partition && exec_within(rs, partition->second, held) ? partition->first : rs.exec;
}
}   // namespace

bool addtid_slots_overlap(const SpirvCompute& b, uint64_t slot, uint64_t other) {
    const auto m0 = static_cast<uint32_t>(slot >> 32),
               other_m0 = static_cast<uint32_t>(other >> 32);
    uint32_t base = 0, other_base = 0;
    if (other_m0 != m0 &&
        (!b.uconst_literal(m0, &base) || !b.uconst_literal(other_m0, &other_base)))
        return true;
    const uint32_t a = other_base + (static_cast<uint32_t>(other) & 0xffffu);
    const uint32_t c = base + (static_cast<uint32_t>(slot) & 0xffffu);
    return std::min(a - c, c - a) < 4u * b.wave_size;
}

bool addtid_never_spilled(const SpirvCompute& b, uint64_t key) {
    return b.separate_addtid_spills &&
           !b.looped_addtid_offsets.contains(static_cast<uint32_t>(key));
}

ScalarSourceMarks unspilled_addtid_marks() {
    ScalarSourceMarks marks;
    marks.placeholder = marks.hard = marks.arbitrary = true;
    marks.spilled_exec = ScalarSourceMarks::kNoSpilledExec;
    return marks;
}

void record_addtid_spill(SpirvCompute& b, RegState& rs, const Rdna2Inst& write, uint32_t m0) {
    const uint64_t key = (static_cast<uint64_t>(m0) << 32) | write.literal;
    // CONFIDENCE: HIGH -- an overlapping slot holds this value in some lanes. The model cannot
    // express that; end it.
    const auto overlaps = [&](uint64_t other) {
        return other != key && addtid_slots_overlap(b, key, other);
    };
    if (std::erase_if(rs.lds_addtid, [&](const auto& slot) { return overlaps(slot.first); }))
        b.separate_addtid_spills = false;   // from here on, an absent slot may have been spilled
    std::erase_if(rs.lds_addtid_marks, [&](const auto& slot) { return overlaps(slot.first); });
    auto marks = vector_word(rs, write.src[1].value);
    const auto value = rs.vreg.find(write.src[1].value);
    uint32_t stored = value != rs.vreg.end() ? value->second : 0;
    if (!stored) {
        stored = b.uconst(0);
        marks.placeholder = marks.hard = true;   // the spill stores the absent word's zero
        marks.outside_exec = 0;
        marks.blanket_roots.clear();
    }
    if (rs.exec_narrowed) {
        const auto held = rs.lds_addtid.find(key);
        const auto held_marks = rs.lds_addtid_marks.find(key);
        const bool holds =
            held != rs.lds_addtid.end() && held->second && held_marks != rs.lds_addtid_marks.end();
        // CONFIDENCE: HIGH -- a lane outside EXEC does not write its slot, so it keeps what this
        // path spilled there before.
        if (holds && held->second != stored) stored = b.sel(rs.exec, stored, held->second);
        // The other lanes may have spilled on an earlier trip, and that word is not at hand. Reloads
        // then need the proof that their lanes are among these.
        if (!holds && !addtid_never_spilled(b, key)) b.separate_addtid_spills = false;
        marks = narrowed_spill_marks(rs, marks, holds ? &held_marks->second : nullptr,
                                     addtid_never_spilled(b, key));
        marks.spilled_exec = widened_spilled_exec(rs, holds ? held_marks->second.spilled_exec
                                                            : ScalarSourceMarks::kNoSpilledExec);
    }
    rs.lds_addtid[key] = stored;
    // A spill carries the canonical proof, not a VGPR generation view.
    marks.current_roots.reset();
    rs.lds_addtid_marks[key] = std::move(marks);
}

bool addtid_reload_is_spilled(const SpirvCompute& b, const RegState& rs, uint32_t pc,
                              uint64_t key) {
    if (b.separate_addtid_spills) return true;   // the slot's marks answer for the other lanes
    const auto marks = rs.lds_addtid_marks.find(key);
    if (marks == rs.lds_addtid_marks.end() || !marks->second.spilled_exec) return true;
    const uint32_t spilled = marks->second.spilled_exec;
    return rs.proven_addtid_reload == pc ||
           (spilled != ScalarSourceMarks::kNoSpilledExec && exec_within(rs, rs.exec, spilled)) ||
           vector_word_defined_in_exec(rs, marks->second, rs.exec);   // a defined word was spilled
}

std::optional<RelativeBankSourceProof>
relative_bank_source_proof(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in) {
    return prove_relative_bank_source(b, rs, in, source_roots_in_exec);
}

ScalarSourceMarks vector_relative_source_marks(const SpirvCompute& b, const RegState& rs,
                                               const Rdna2Inst& in) {
    ScalarSourceMarks missing;
    missing.placeholder = missing.hard = true;
    const auto m0 = rs.sreg.find(124);
    // A loop that counts in M0 (or copies its counter there) assumes the counter is supplied. That
    // assumption is an obligation of the result, like any other operand's.
    const bool assumed = sreg_word_blanket_only(rs, 124);
    if (b.allocated_vgprs && m0 != rs.sreg.end() &&
        (assumed || !sreg_word_may_be_fabricated(rs, 124))) {
        const auto sources = relative_vgpr_sources(b, rs, in);
        if (!sources) return missing;
        ScalarSourceMarks marks;
        if (assumed && sreg_word_may_be_fabricated(rs, 124)) {
            marks.placeholder = true;
            marks.blanket_roots = rs.sreg_loop_blanket.at(124);
        }
        for (int reg : *sources) {
            if (rs.vgpr_lane_slots.contains(reg) || rs.vgpr_lane_mask_slots.contains(reg))
                return missing;
            union_marks(marks, vector_word(rs, reg), &rs, true);
        }
        marks.memory = marks.memory || rs.sreg_memory_pattern.contains(124);
        return marks;
    }
    uint32_t offset = 0;
    if (m0 == rs.sreg.end() || sreg_word_may_be_fabricated(rs, 124) ||
        !relative_constant_offset(b, m0->second, offset))
        return missing;
    const uint64_t selected = static_cast<uint64_t>(in.src[0].value) + offset;
    if (selected > 255) return missing;
    const auto value = rs.vreg.find(static_cast<int>(selected));
    if (value == rs.vreg.end() || !value->second) return missing;
    auto marks = vector_word(rs, static_cast<int>(selected));
    marks.memory = marks.memory || rs.sreg_memory_pattern.contains(124);
    return marks;
}

ScalarSourceMarks vector_lane_read_marks(const RegState& rs, const Rdna2Inst& in) {
    const int reg = in.src[0].value;
    if (in.src[1].kind == OperandKind::InlineInt &&
        (rs.vgpr_lane_slots.contains(reg) || rs.vgpr_lane_mask_slots.contains(reg))) {
        return lane_slot_marks(rs, {reg, in.src[1].value});
    }
    // Ordinary constant AND dynamic lane reads have the same possible source words. A clean
    // overwritten constant spill slot above remains separate from other lanes' marks.
    auto marks = vector_word(rs, reg);
    marks.current_roots.reset();   // a selected lane need not belong to the current reader's EXEC
    return marks;
}

bool fresh_mask_sources_defined(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in) {
    if (!(b.is_compute || b.is_fragment) || (b.wave_size != 64 && b.wave_size != 32)) return true;
    const bool predicate = in.fmt == Rdna2Format::VOPC || vop3_writes_mask_sdst(in) ||
                           (in.fmt == Rdna2Format::VOP2 && in.opcode >= 0x28 && in.opcode <= 0x2a);
    if (!predicate) return true;
    // Read before the destination replaces its prior lifetime. This uses decoded source counts and
    // physical widths, including both words of wide comparisons and marked ordinary VALU relays.
    // A memory-loaded value can form a fresh predicate; a missing spill's zero storage cannot.
    const auto marks = scalar_source_marks(rs, in);
    const auto observe = [&](bool defined) {
        ir::analysis::word_census_fresh_mask(in, marks, defined);
    };
    if (!marks.placeholder) {
        observe(true);
        return true;
    }
    // Keep the existing admission verdict. Observe each actual source's active roots
    // before their union can lose distinct EXEC owners; never erase earlier reads.
    const auto operand_roots = predicate_operand_roots(rs, in, &source_roots_in_exec);
    const auto observed = [&](uint64_t root) {
        return !operand_roots || operand_roots->contains(root);
    };
    // The predicate reads only the lanes its own EXEC enables, and its result is masked by that EXEC,
    // so a placeholder confined to the lanes outside the same EXEC value is never observed.
    // CONFIDENCE: HIGH -- an un-narrowed EXEC equal to the owner is the same immutable value, so
    // the read enables exactly the owner's lanes (#5174 case c: a partition of the launch EXEC
    // whose two arms rejoin and are read after the restore).
    if ((marks.hard || marks.scoped_complete_word) && marks.outside_exec != 0 &&
        (rs.exec_narrowed || rs.exec == marks.outside_exec) &&
        exec_within(rs, rs.exec, marks.outside_exec)) {
        observe(true);
        // An unchanged SSA EXEC owner does not prove the next iteration's carried value. Record
        // the header obligation before accepting this scoped read; the back edge checks it.
        // The lanes outside the owner are not read, so neither is their arbitrary-outside root.
        for (uint64_t root : source_roots_in_exec(rs, marks, rs.exec))
            if (!arbitrary_outside_root(root) && observed(root))
                b.loop_blanket_roots_read.insert(root);
        return true;
    }
    const bool strict = in.pc >= b.strict_loop_condition.first &&
                        in.pc < b.strict_loop_condition.second;
    observe(!marks.hard && !marks.blanket_roots.empty());
    if (marks.hard && marks.arbitrary && !strict) {
        // CONFIDENCE: MED -- #5174 / #5185 policy (decisions on the issues, 2026-10-15): every
        // lane this read may find missing holds an arbitrary value -- the launch value of a VGPR
        // hardware never loaded and nothing wrote, or a deterministic function of such values and
        // defined ones. Hardware holds an earlier wave's leftovers there, and the value supplied
        // here is one hardware could hold: there is no lane identity to fabricate. Defined lanes
        // still owe their loop obligations.
        for (const auto root : marks.blanket_roots)
            if (observed(root)) b.loop_blanket_roots_read.insert(root);
        return true;
    }
    // The union above keeps no owner when two words have different ones, as S and V do in
    //     v_readfirstlane_b32 S, V ;  v_cmp_eq_u32 vcc, S, V
    // under an EXEC within both.
    if (const auto roots = marks.hard ? roots_of_words_defined_in_exec(rs, in) : std::nullopt) {
        for (const auto root : *roots)
            if (!arbitrary_outside_root(root)) b.loop_blanket_roots_read.insert(root);
        return true;
    }
    if (marks.hard || marks.blanket_roots.empty()) return false;
    // These roots name defined loop seeds, whose back edges the existing loop proof checks.
    for (const auto root : marks.blanket_roots)
        if (observed(root)) b.loop_blanket_roots_read.insert(root);
    return true;
}

std::string describe_exec_chain(const RegState& rs, uint32_t mask) {
    std::string text;
    for (int hop = 0; mask && hop < 64; ++hop) {
        text += (hop ? " < %" : " %") + std::to_string(mask);
        const auto parent = rs.exec_subset_of.find(mask);
        mask = parent == rs.exec_subset_of.end() ? 0u : parent->second;
    }
    return text;
}

std::string describe_undefined_mask_sources(const RegState& rs, const Rdna2Inst& in) {
    std::string text;
    const auto name_word = [&](const char* file, int reg, uint32_t owner) {
        text += file + std::to_string(reg);
        if (!owner) {
            text += "=undefined in some lane, no EXEC known to hold it;";
            return;
        }
        text += "=known in EXEC %" + std::to_string(owner) + ", read under" +
                describe_exec_chain(rs, rs.exec) + (rs.exec_narrowed ? ";" : " (whole wave);");
    };
    for (uint32_t source = 0; source < in.n_src; ++source) {
        const int reg = in.src[source].value;
        if (in.src[source].kind == OperandKind::SGPR && sreg_word_may_be_fabricated(rs, reg) &&
            !sreg_word_blanket_only(rs, reg)) {
            const auto* scope = current_scalar_exec_scope(rs, reg);
            name_word(" s", reg, scope ? scope->outside_exec : 0u);
        }
        if (in.src[source].kind != OperandKind::VGPR) continue;
        for (uint32_t word = 0; word < vector_provenance_source_span(in, source); ++word) {
            const auto marks = vector_word(rs, reg + static_cast<int>(word));
            if (!marks.placeholder || (!marks.hard && !marks.blanket_roots.empty())) continue;
            name_word(" v", reg + static_cast<int>(word), marks.outside_exec);
        }
    }
    return text;
}

bool native_interpolation_publishes(const SpirvCompute& b, const Rdna2Inst& in) {
    // CONFIDENCE: HIGH -- only the existing native fragment lowering publishes this Input
    // word. P1 remains its no-op, and owned packets still need the architectural P1/old-P2/M0
    // inputs. Neither a decoder write span nor a CFG storage reload authenticates this fact.
    if (!b.is_fragment || b.is_compute || b.is_vertex || b.ngg_workgroup_shell || b.ngg_one_lane ||
        b.guest_stage != GuestShaderStage::Fragment ||
        b.physical_domain != PhysicalExecutionDomain::Invocation || in.fmt != Rdna2Format::VINTRP ||
        (in.opcode != 1 && in.opcode != 2) || in.len_dwords != 1 || in.n_src != 1 ||
        in.dst.kind != OperandKind::VGPR || in.dst.value < 0 || in.dst.value > 255 ||
        in.src[0].kind != OperandKind::VGPR || in.src[0].value < 0 || in.src[0].value > 255 ||
        in.vintrp_attr >= 32 || in.vintrp_chan > 3 || in.has_modifier || in.has_sdwa ||
        in.has_dpp || in.has_literal || in.sdst.kind != OperandKind::None ||
        in.words[0] != (0xc8000000u | (in.opcode << 16u) |
                        (static_cast<uint32_t>(in.dst.value) << 18u) | (in.vintrp_attr << 10u) |
                        (in.vintrp_chan << 8u) | static_cast<uint32_t>(in.src[0].value)))
        return false;
    const auto* layout = b.fragment_interpolation;
    const uint32_t attribute = 1u << in.vintrp_attr;
    if (!layout || !layout->valid || !(layout->attribute_mask & attribute)) return false;
    if (in.opcode == 1) return (layout->smooth_mask & attribute) != 0;
    return in.src[0].value < 3 &&
           (layout->requires_geometry
                ? layout->parameter_locations[in.vintrp_attr][in.src[0].value] < 32
                : in.src[0].value == 2);
}

void record_native_interpolation_publication(const SpirvCompute& b, RegState& rs,
                                             const Rdna2Inst& in) {
    rs.native_interpolation_publication = {};
    if (!rs.vector_native_interpolation || !rs.exec || !native_interpolation_publishes(b, in))
        return;
    const auto value = rs.vreg.find(in.dst.value);
    if (value == rs.vreg.end() || !value->second) return;
    rs.native_interpolation_publication = {in.pc, in.dst.value, rs.exec, value->second};
    note_placeholder_native_input(b, rs, in);
}

namespace {
// CONFIDENCE: HIGH -- a loaded texel is only as good as its address, whatever EXEC is and whatever
// the destination held before (#5064). The instruction's own source marks do not see the address
// words; the lowering recorded them in mimg_sources. Folding them in here, before the old word is
// met, makes a missing address word a source like any other: a hard one leaves a hard result, an
// arbitrary one an arbitrary result (#5193), and a loop-carried one its loop's obligation.
ScalarSourceMarks with_image_address(const RegState& rs, const Rdna2Inst& in,
                                     ScalarSourceMarks source) {
    const auto& proof = rs.mimg_sources;
    if (in.fmt != Rdna2Format::MIMG || proof.pc != in.pc || !proof.enabled) return source;
    if (!proof.defined) {
        source.arbitrary = mimg_result_may_be_arbitrary(rs, in);
        source.placeholder = source.hard = true;
        source.outside_exec = 0;
    } else if (!proof.roots.empty()) {
        source.placeholder = true;
        source.blanket_roots.insert(proof.roots.begin(), proof.roots.end());
    }
    return source;
}
}   // namespace

namespace {
// CONFIDENCE: HIGH -- V_MOVRELD_B32 (ISA 70648 12.8) writes VGPR[D + M0] in the lanes of EXEC. So in
// every lane a register of the range holds the source or its old word. With a defined index and a
// source defined in EXEC it misses exactly the lanes it missed before. The loop obligations of both
// come back here to be owed by the register; nullopt when either is not defined.
std::optional<std::set<uint64_t>> indexed_write_roots(const RegState& rs,
                                                      const ScalarSourceMarks& source) {
    if (!rs.sreg.contains(124) || !vector_word_defined_in_exec(rs, source, rs.exec))
        return std::nullopt;
    auto roots = source_roots_in_exec(rs, source, rs.exec);
    std::erase_if(roots, arbitrary_outside_root);
    if (sreg_word_may_be_fabricated(rs, 124)) {
        if (!sreg_word_blanket_only(rs, 124)) return std::nullopt;
        const auto& index = rs.sreg_loop_blanket.at(124);
        roots.insert(index.begin(), index.end());
    }
    return roots;
}

ScalarSourceMarks with_loop_roots(ScalarSourceMarks marks, const std::set<uint64_t>& roots) {
    marks.current_roots.reset();
    if (roots.empty()) return marks;
    marks.placeholder = true;   // soft when the register was defined
    // Hard without a known owner and not arbitrary: no lane is claimed, so none owes anything.
    if (!marks.hard || marks.outside_exec || marks.arbitrary)
        marks.blanket_roots.insert(roots.begin(), roots.end());
    if (marks.scoped_complete_word) marks.scoped_blanket_roots.insert(roots.begin(), roots.end());
    return marks;
}
}   // namespace

void record_vector_word_marks(RegState& rs, const Rdna2Inst& in,
                              const ScalarSourceMarks& instruction_source) {
    const ScalarSourceMarks source = with_image_address(rs, in, instruction_source);
    const VectorWordTrace trace(rs, in);
    const ir::analysis::WordCensusResult census;
    // Asked first: the destination may be SRC0 itself.
    const bool quad_perm = quad_perm_completes_active_word(rs, in);
    const auto current_roots = snapshot_current_word_roots(rs, in, source, source_roots_in_exec);
    note_placeholder_image_addresses(rs, in);
    const auto interpolation = std::exchange(rs.native_interpolation_publication, {});
    const bool native_image = consume_native_image_result(rs, in);
    const auto value = rs.vreg.find(in.dst.value);
    const bool published_interpolation =
        rs.vector_native_interpolation && in.fmt == Rdna2Format::VINTRP &&
        (in.opcode == 1 || in.opcode == 2) && interpolation.pc == in.pc &&
        interpolation.destination == in.dst.value && interpolation.exec == rs.exec &&
        interpolation.value && value != rs.vreg.end() && interpolation.value == value->second;
    const bool full_exec = !rs.exec_narrowed || rs.vector_full_exec;
    if (rdna2_instruction_may_change_exec(in))
        rs.vector_full_exec = vector_exec_is_full_after_write(in, full_exec, rs.vector_wave_size);
    if (vector_write_leaves_old_word(in, rs.vector_native_interpolation)) return;
    const uint32_t width = rdna2_vgpr_write_count(in);
    if (!width) return;
    const bool relative = in.fmt == Rdna2Format::VOP1 && in.opcode == kVop1OpcodeMovreldB32;
    const bool preserve = vector_write_depends_on_old_word(in, full_exec);
    // CONFIDENCE: HIGH -- these reads are complete in their active lanes exactly as a buffer
    // load is; only this transfer function uses that fact (CFG DATA facts keep their own).
    const bool complete = published_interpolation || native_image || quad_perm ||
                          complete_full_word_write(in) || memory_read_completes_active_word(in);
    const int end = relative ? rs.max_vgpr + 1 : in.dst.value + static_cast<int>(width);
    const auto indexed_roots = relative ? indexed_write_roots(rs, source) : std::nullopt;
    for (int reg = in.dst.value; reg < end; ++reg) {
        const auto old = vector_word(rs, reg);
        if (indexed_roots) {
            set_word(rs.vreg_source_marks, reg, with_loop_roots(old, *indexed_roots));
            continue;
        }
        // CONFIDENCE: HIGH -- an accumulating or partial lane-mapped write computes each lane it
        // executes from that lane's sources and that lane's old word. With the old word as one more
        // source it is a complete write: what the lanes outside EXEC owe does not enter it.
        ScalarSourceMarks read = source;
        bool whole = complete;
        if (!complete && rs.exec_narrowed && !relative && !rdna2_instruction_may_change_exec(in) &&
            !memory_result(in) && lane_mapped_vector_write(in)) {
            ScalarSourceMarks with_old = source;
            union_marks(with_old, old, &rs, true);
            if (vector_word_defined_in_exec(rs, with_old, rs.exec)) {
                read = std::move(with_old);
                whole = true;
            }
        }
        ScalarSourceMarks result = read;
        result.current_roots.reset();
        // CONFIDENCE: HIGH -- RDNA2 70648's ordinary VALU writes retain inactive lanes; WRITELANE
        // replaces one selected lane regardless of EXEC. Partial/relative writes retain old bits.
        if (preserve) union_marks(result, old, &rs);
        // CONFIDENCE: MED -- #5185: each written lane is a deterministic function of the lanes the
        // instruction reads -- its own lane for a lane-wise form, others for DPP, permlane or
        // WRITELANE -- and a kept lane is the old word's. The source meet and the old-word meet
        // above are per word, so they cover every lane a cross-lane form can read: the result is
        // arbitrary exactly when no word it read (old word included) carries a hard lane. An
        // M0-relative write gives each word of its range the source or the old word, so the same
        // meet covers it -- but only while M0 is genuine: these marks do not carry M0, and a
        // fabricated one replaces a different word than hardware did. Loaded lanes are defined
        // when their address is (a clean read), and arbitrary only from a bounded read at an
        // address with arbitrary lanes (#5193): the source marks say so for buffer, LDS and
        // relocated GLOBAL reads (vector_source_marks, note_memory_address), and an image read's
        // address is its source proof, its source marks being address-blind. Inactive lanes keep
        // the old word, met above.
        const bool m0_unknown =
            relative && (!rs.sreg.contains(124) || sreg_word_may_be_fabricated(rs, 124));
        const bool loaded_arbitrary = in.fmt == Rdna2Format::MIMG
                                          ? mimg_result_may_be_arbitrary(rs, in)
                                          : !read.placeholder || read.arbitrary ||
                                                (!read.hard && !read.blanket_roots.empty());
        // CONFIDENCE: HIGH -- a pixel module keeps the lane V_WRITELANE writes in a slot of its own
        // (RegState::vgpr_lane_slots) and not in the register's word, which then misses a real value.
        const bool lane_kept_apart =
            rs.vector_native_interpolation &&
            rdna2_instruction_effects(in).lane_flow == Rdna2LaneFlow::WriteLane;
        bool arbitrary = result.arbitrary && !m0_unknown && !lane_kept_apart &&
                         (!memory_result(in) || loaded_arbitrary);
        if (arbitrary && in.fmt == Rdna2Format::MIMG)
            result.blanket_roots.insert(rs.mimg_sources.roots.begin(), rs.mimg_sources.roots.end());
        // Only a complete write can grant new confinement. An incomplete lane-mapped write keeps
        // the existing meet of source and old-word confinement; selected-lane, relative and
        // cross-lane writes cannot retain that proof.
        const bool narrowed_write = rs.exec_narrowed && !rdna2_instruction_may_change_exec(in);
        if (!whole && !lane_mapped_vector_write(in)) {
            result.outside_exec = 0;
        } else if (narrowed_write && whole) {
            // Outside EXEC the old word survives; inside it the result is the source relayed.
            const bool image_proof = in.fmt == Rdna2Format::MIMG && result.hard;
            const bool defined_inside =
                vector_word_defined_in_exec(rs, read, rs.exec) &&
                (!image_proof || (rs.mimg_sources.pc == in.pc && rs.mimg_sources.enabled &&
                                  rs.mimg_sources.defined));
            result.outside_exec = defined_inside ? rs.exec : 0u;
            result.scoped_complete_word =
                defined_inside &&
                ((lane_mapped_vector_write(in) && !memory_result(in)) || quad_perm ||
                 (in.fmt == Rdna2Format::MUBUF &&
                  (arbitrary_read_form(in) || current_roots.atomic_result)) ||
                 (in.fmt == Rdna2Format::MIMG && !current_roots.atomic_result &&
                  rs.mimg_sources.pc == in.pc && rs.mimg_sources.enabled &&
                  rs.mimg_sources.defined));
            // What a source assumes about the lanes outside its owner is about lanes this write
            // does not read.
            const auto roots_read = [&] {
                auto roots = source_roots_in_exec(rs, read, rs.exec);
                std::erase_if(roots, arbitrary_outside_root);
                return roots;
            };
            if (result.scoped_complete_word) {
                result.scoped_blanket_roots = roots_read();
                if (in.fmt == Rdna2Format::MIMG)
                    result.scoped_blanket_roots.insert(rs.mimg_sources.roots.begin(),
                                                       rs.mimg_sources.roots.end());
                // A GLC return's predicated fallback still reads its old VDATA.
                if (current_roots.atomic_result)
                    result.scoped_blanket_roots.insert(current_roots.view.roots.begin(),
                                                       current_roots.view.roots.end());
            }
            if (defined_inside && result.hard) {
                // A narrower write leaves genuine old lanes in the rest of the prior owner. Keep
                // that wider domain and its carried obligation; an equal-owner complete write
                // replaces the whole required domain and depends only on its current sources.
                const bool old_owner = old.hard || old.scoped_complete_word;
                const bool keep_wider = old_owner && old.outside_exec != 0 &&
                                        old.outside_exec != rs.exec &&
                                        exec_within(rs, rs.exec, old.outside_exec);
                result.blanket_roots = roots_read();
                if (current_roots.atomic_result)
                    result.blanket_roots.insert(current_roots.view.roots.begin(),
                                                current_roots.view.roots.end());
                if (image_proof)
                    result.blanket_roots.insert(rs.mimg_sources.roots.begin(),
                                                rs.mimg_sources.roots.end());
                // CONFIDENCE: HIGH -- the second arm of a partition: EXEC = whole & ~part with
                // part a proved subset of whole. An old word confined within part (its missing
                // lanes lie outside a superset of part) misses no lane of part, and this write
                // completes the rest of whole, so the result misses lanes only outside whole.
                const auto partition = exec_partition(rs, rs.exec);
                const bool completes_partition =
                    !keep_wider && old_owner && old.outside_exec != 0 && partition.has_value() &&
                    exec_within(rs, partition->second, old.outside_exec);
                if (keep_wider || completes_partition) {
                    result.outside_exec = keep_wider ? old.outside_exec : partition->first;
                    result.blanket_roots.insert(old.blanket_roots.begin(), old.blanket_roots.end());
                    if (result.scoped_complete_word) {
                        for (const uint64_t root : old.scoped_complete_word
                                                       ? old.scoped_blanket_roots
                                                       : old.blanket_roots)
                            if (!arbitrary_outside_root(root))
                                result.scoped_blanket_roots.insert(root);
                    }
                }
                // A hard word can also have an independent active proof. Its retained
                // inactive lanes still owe their global roots after this overwrite.
                if (old.hard && old.scoped_complete_word)
                    result.blanket_roots.insert(old.blanket_roots.begin(), old.blanket_roots.end());
                // CONFIDENCE: HIGH -- every lane inside EXEC is written here from defined
                // sources, so each undefined lane of the result is an undefined lane of the old
                // word outside EXEC, as arbitrary as the old word's were (#5174). A source's own
                // undefined lanes lie outside EXEC, where this write reads nothing.
                arbitrary = old.placeholder && old.hard && old.arbitrary;
                // CONFIDENCE: MED -- a soft old word adds no hard lane either: outside EXEC its
                // lanes are defined once its roots hold, which the result now owes (#5193).
                const bool old_soft = old.placeholder && !old.hard && !old.blanket_roots.empty();
                if (old_soft) {
                    arbitrary = true;
                    result.blanket_roots.insert(old.blanket_roots.begin(), old.blanket_roots.end());
                }
                // CONFIDENCE: HIGH -- a defined or soft old word leaves no missing lane outside
                // EXEC, and inside it the sources are defined: the result misses no lane at all.
                // It owes the loop obligations of both, and is defined outright when there are
                // none. Narrowing the owner to EXEC here lost exactly that at the join that ends
                // this EXEC (#5174: Kena ps 0x5009050000 pc58, a hard source confined to the saved
                // mask written under its second arm over a complete image result; GTA V's parallax
                // loop). A source's "arbitrary outside its owner" root is about lanes this write does
                // not read, as in fresh_mask_sources_defined; one the old word owes is not, and
                // keeps the weaker form.
                if ((old_soft || !old.placeholder) &&
                    std::none_of(old.blanket_roots.begin(), old.blanket_roots.end(),
                                 arbitrary_outside_root)) {
                    std::erase_if(result.blanket_roots, arbitrary_outside_root);
                    arbitrary = result.hard = false;
                    result.placeholder = !result.blanket_roots.empty();
                    // A soft result keeps this EXEC's own proof beside the loop's: a reader inside
                    // it owes only the sources, and it still stands if the loop's proof fails.
                    if (!result.placeholder || !result.scoped_complete_word)
                        result.outside_exec = 0;
                }
            }
        } else if (narrowed_write && !relative && lane_wise_vector_op(in) &&
                   (!old.placeholder || (!old.hard && !old.blanket_roots.empty())) &&
                   std::none_of(old.blanket_roots.begin(), old.blanket_roots.end(),
                                arbitrary_outside_root) &&
                   vector_word_defined_in_exec(rs, read, rs.exec)) {
            // CONFIDENCE: HIGH -- the same proof for an accumulating or partial lane-wise write:
            // inside EXEC each lane combines its defined sources with its own old word, outside
            // EXEC the old word survives, and the old word is defined or soft in every lane. Kena
            // ps 0x5006bd0000 pc365 (a v_mac under the cmpx owner over a word written clean before
            // it) lost this, and GTA V's v_fmac over a word its parallax loop leaves soft.
            result.blanket_roots = source_roots_in_exec(rs, read, rs.exec);
            std::erase_if(result.blanket_roots, arbitrary_outside_root);
            result.blanket_roots.insert(old.blanket_roots.begin(), old.blanket_roots.end());
            arbitrary = result.hard = false;
            result.placeholder = !result.blanket_roots.empty();
            // As above: the meet's own proof inside a shared EXEC stands beside the loop's.
            if (!result.placeholder || !result.scoped_complete_word) result.outside_exec = 0;
        }
        // An unconfined hard result keeps the obligations its defined lanes owe a loop proof only
        // while it is arbitrary (as in union_marks); otherwise it is hard with nothing to owe.
        if (result.hard && !result.outside_exec && !arbitrary) result.blanket_roots.clear();
        if (!result.outside_exec) result.scoped_complete_word = false;
        if (!result.scoped_complete_word) result.scoped_blanket_roots.clear();
        result.arbitrary = arbitrary && result.placeholder && result.hard;
        retain_current_word_roots(result, rs, current_roots, source_roots_in_exec);
        set_word(rs.vreg_source_marks, reg, std::move(result));
    }
}

void join_vector_word_marks(VectorWordMarks& into, const VectorWordMarks& other,
                            const RegState* current) {
    // A word with no mark on the other path is defined there: written, or a supplied input. That
    // adds no hard lane, so the arbitrary property of a mark on this path survives (#5185).
    for (const auto& [reg, source] : other) union_marks(into[reg], source, current, false, true);
}

void confine_execz_skip_marks(const RegState& rs, VectorWordMarks& skipped,
                              const VectorWordMarks& taken, uint32_t empty_exec) {
    if (!empty_exec) return;
    // CONFIDENCE: HIGH -- every lane reaching this edge lies outside E = empty_exec. A hard mark
    // says "missing only outside X" (anywhere when X is 0), so on this edge it is also confined:
    //  - outside E itself, since every lane here is;
    //  - outside W, when E = W & ~P with P a proved subset of W (exec_complement_in) and P within
    //    X: a missing lane is outside X, hence outside P, and outside E, so it is outside W. This
    //    is #5172's partition rule for the join of the two arms: the second arm's empty EXEC
    //    is the case where the first arm's owner already covered the whole saved mask.
    // These facts relate immutable EXEC SSA values, so they hold on the skipped edge too.
    const auto partition = exec_partition(rs, empty_exec);
    for (auto& [reg, marks] : skipped) {
        if (!marks.placeholder || !marks.hard) continue;
        const uint32_t prior = marks.outside_exec;
        std::vector<uint32_t> owners;
        if (partition.has_value() && prior && exec_within(rs, partition->second, prior))
            owners.push_back(partition->first);
        if (prior) owners.push_back(prior);
        owners.push_back(empty_exec);
        const auto found = taken.find(reg);
        const uint32_t target = found != taken.end() && found->second.placeholder &&
                                        (found->second.hard || found->second.scoped_complete_word)
                                    ? found->second.outside_exec
                                    : 0u;
        // The meet keeps the narrower of two nested owners, so pick a candidate the taken
        // edge's owner lies within (the meet is then exactly that owner), or else the widest
        // candidate within it. Without a comparable candidate the mark is left as it was.
        const bool taken_defined = found == taken.end() || !found->second.placeholder;
        // A defined taken edge adds no missing lane: the meet keeps this edge's owner as is, so
        // any provable one will do, and the partition's saved mask is the widest of them.
        uint32_t chosen = taken_defined ? owners.front() : 0u;
        if (target)
            for (uint32_t owner : owners)
                if (owner == target || exec_within(rs, target, owner)) {
                    chosen = target;
                    break;
                }
        if (!chosen && target)
            for (uint32_t owner : owners)
                if (exec_within(rs, owner, target)) {
                    chosen = owner;
                    break;
                }
        if (!chosen || chosen == prior) continue;
        // Which lanes are undefined does not change, so neither does arbitrary.
        marks.outside_exec = chosen;
    }
}

void retire_vector_word_roots(ScalarSourceMarks& marks, const std::set<uint64_t>& violated) {
    const auto invalid = [&](const auto& roots) {
        return std::any_of(roots.begin(), roots.end(),
                           [&](uint64_t root) { return violated.contains(root); });
    };
    if (invalid(marks.blanket_roots)) {
        marks.arbitrary = false;   // a defined lane relied on the assumption
        const bool scoped = marks.scoped_complete_word && marks.outside_exec &&
                            !invalid(marks.scoped_blanket_roots);
        marks.blanket_roots = scoped ? marks.scoped_blanket_roots : std::set<uint64_t>{};
        marks.hard = true;
        marks.scoped_complete_word = false;
        if (!scoped) marks.outside_exec = 0;
        marks.scoped_blanket_roots.clear();
    } else if (marks.scoped_complete_word && invalid(marks.scoped_blanket_roots)) {
        marks.outside_exec = 0;
        marks.scoped_complete_word = false;
        marks.scoped_blanket_roots.clear();
    }
}

bool vector_word_defined_in_exec(const RegState& rs, const ScalarSourceMarks& marks,
                                 uint32_t exec) {
    const bool defined =
        !marks.placeholder ||
        (marks.hard ? marks.outside_exec != 0 && exec_within(rs, exec, marks.outside_exec)
                    : !marks.blanket_roots.empty());
    ir::analysis::word_census_active_word(rs, marks, exec, defined);
    return defined;
}

void begin_mimg_source_proof(RegState& rs, uint32_t pc) {
    rs.mimg_sources = {pc, /*enabled=*/true, true, true, {}, {}};
}

void record_mimg_source_word(RegState& rs, int reg) {
    auto& proof = rs.mimg_sources;
    if (!proof.enabled || !proof.words.insert(reg).second) return;
    const auto value = rs.vreg.find(reg);
    const auto marks = vector_word(rs, reg);
    const bool defined = reg >= 0 && reg <= 255 && value != rs.vreg.end() && value->second &&
                         vector_word_defined_in_exec(rs, marks, rs.exec);
    ir::analysis::word_census_image_address(reg, marks, defined);
    if (!defined) proof.defined = false;
    // #5193: an arbitrary address word (a value hardware could have held) leaves the read
    // arbitrary, not hard; any other undefined word is a hard lane.
    const bool arbitrary_word = marks.placeholder && marks.hard && marks.arbitrary;
    if (reg < 0 || reg > 255 || (!arbitrary_word && !defined)) proof.no_hard = false;
    for (const uint64_t root : source_roots_in_exec(rs, marks, rs.exec))
        if (!defined || !arbitrary_outside_root(root)) proof.roots.insert(root);
}

void record_mimg_address_operand(RegState& rs, const Rdna2Inst& in, uint32_t index) {
    // NSA's first VGPR is VADDR; subsequent register numbers come from the actual extra dwords.
    // Zero padding beyond the encoded instruction cannot invent an additional v0 operand.
    if (rs.mimg_sources.enabled && in.len_dwords > 2u && index > 0u &&
        2u + (index - 1u) / 4u >= in.len_dwords)
        rs.mimg_sources.defined = rs.mimg_sources.no_hard = false;
}

uint32_t read_mimg_source_word(SpirvCompute& b, RegState& rs, int reg) {
    record_mimg_source_word(rs, reg);
    const auto value = rs.vreg.find(reg);
    return value == rs.vreg.end() ? b.uconst(0) : value->second;
}

int mimg_address_vgpr(RegState& rs, const Rdna2Inst& in, uint32_t index) {
    record_mimg_address_operand(rs, in, index);
    if (in.len_dwords <= 2u) return in.src[0].value + static_cast<int>(index);
    if (!index) return in.src[0].value;
    const uint32_t offset = index - 1u;
    return static_cast<int>((in.words[2u + offset / 4u] >> (8u * (offset % 4u))) & 0xffu);
}

void mark_vector_loop_carried(RegState& rs, const std::vector<Rdna2Inst>& ins, uint32_t lo,
                              uint32_t hi, std::map<int, std::set<uint64_t>>& carried,
                              std::map<int, uint32_t>& confined, std::set<int>* arbitrary,
                              const std::set<int>& no_arbitrary) {
    std::set<int> vectors, scalars;
    loop_written_regs(ins, lo, hi, vectors, scalars);
    for (int reg : vectors) {
        auto source = vector_word(rs, reg);
        const int root_word = kVectorBlanketBase + reg;
        const bool keeps_arbitrary = arbitrary && !no_arbitrary.contains(reg);
        if (keeps_arbitrary && source.placeholder && source.hard && source.arbitrary &&
            source.outside_exec == 0) {
            // CONFIDENCE: MED -- #5193 companion rule: an unconfined arbitrary preheader word
            // keeps the property at the header. Each lane holds an arbitrary value or a defined
            // one; the back edge must bring in no hard lane, which LoopBlanketCheck verifies
            // (loop_root_verdicts), refusing any read that relied on this root otherwise. Its
            // defined lanes keep their preheader obligations beside this header's root.
            carried[root_word] = source.blanket_roots;
            arbitrary->insert(root_word);
            source.blanket_roots.insert(blanket_root(lo, root_word));
            rs.vreg_source_marks[reg] = std::move(source);
            continue;
        }
        // Every header generation needs its own backedge obligation. A preheader's complete
        // writer proves neither a soft nor a confined hard PHI's next iteration.
        source.scoped_complete_word = false;
        source.scoped_blanket_roots.clear();
        if (!source.hard) { source.outside_exec = 0; }
        const bool confined_arbitrary =
            keeps_arbitrary && source.placeholder && source.hard && source.arbitrary;
        if (rs.vreg.contains(reg) && (!source.hard || source.outside_exec != 0)) {
            carried[root_word] = source.blanket_roots;
            if (source.hard) confined[root_word] = source.outside_exec;
            source.blanket_roots.insert(blanket_root(lo, root_word));
            if (confined_arbitrary) {
                // CONFIDENCE: MED -- the lanes outside the owner stay arbitrary at the header
                // under their own root, which the back edge checks (loop_root_verdicts).
                carried[root_word + kArbitraryOutsideRootOffset];
                source.blanket_roots.insert(
                    blanket_root(lo, root_word + kArbitraryOutsideRootOffset));
            }
        } else {
            source.hard = true;
            source.blanket_roots.clear();
        }
        // The loop writes this word, so its back edge may carry a value into any lane, and this
        // header cannot yet know whether the body computes it from a hard input (#5185) -- except
        // under the arbitrary-outside root above, which the back edge checks.
        source.arbitrary = confined_arbitrary && rs.vreg.contains(reg) && source.outside_exec != 0;
        source.placeholder = true;
        rs.vreg_source_marks[reg] = std::move(source);
    }
}

ScalarSourceMarks carried_word_marks(const RegState& rs, int word) {
    if (word == kSccBlanketWord) return scc_marks(rs);
    if (slot_blanket_word(word)) return lane_slot_marks(rs, slot_of_blanket_word(word));
    if (vector_blanket_word(word)) return vector_word(rs, word - kVectorBlanketBase);
    ScalarSourceMarks marks;
    marks.placeholder = merge_edge_word_fabricated(rs, word);
    const auto blanket = rs.sreg_loop_blanket.find(word);
    marks.hard = marks.placeholder && !sreg_word_blanket_only(rs, word);
    if (marks.placeholder && !marks.hard) marks.blanket_roots = blanket->second;
    return marks;
}

}   // namespace prosper::gpu
