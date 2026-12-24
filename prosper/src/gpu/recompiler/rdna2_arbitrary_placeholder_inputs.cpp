// A new arbitrary admission cannot expose an unrelated missing hardware input as zero.
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/ir/analysis/emission_facts.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"
#include "gpu/recompiler/ir/lower/vop1_compute_readfirst.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_cfg_local_index_waterfall.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_scalar_exec_scopes.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace prosper::gpu {
namespace {
bool reject_input(SpirvCompute& b, const Rdna2Inst& in, const PlaceholderWord& read,
                  const PlaceholderRoots& roots, bool* ok) {
    b.diagnostic.placeholder_origins =
        std::make_shared<const std::string>(format_placeholder_origins(roots));
    b.stage_reject_pc = in.pc;
    b.stage_reject_reason = "hard-placeholder-read";
    const char* file = read.file == PlaceholderFile::Scalar   ? "s"
                       : read.file == PlaceholderFile::Vector ? "v"
                       : read.file == PlaceholderFile::Spill  ? "spill-v"
                                                              : "scc";
    log_recompile_diagnostic(
        b.diagnostic, "hard-placeholder-read", "alu",
        "pc=%u read=%s%s an arbitrary retry still requires every real input", in.pc, file,
        read.file == PlaceholderFile::Scc ? "" : std::to_string(read.reg).c_str());
    if (ok) *ok = false;
    return true;
}

ir::analysis::ReadfirstRoutes readfirst_routes(const SpirvCompute& b) {
    ir::analysis::ReadfirstRoutes routes;
    for (const ReadfirstSite& site : b.readfirst_sites)
        if (site.route != ReadfirstRoute::Wave) routes.own_lane.push_back(site.pc);
    routes.first_lane = [&b](uint32_t pc) { return ir::native_compute_takes_first_lane(b, pc); };
    return routes;
}

bool hard_operand(const RegState& rs, const Operand& operand, PlaceholderWord& word,
                  bool& missing) {
    if (operand.kind == OperandKind::VGPR) {
        word = {PlaceholderFile::Vector, operand.value};
        const auto value = rs.vreg.find(operand.value);
        // A lowering may reserve VDST before reading an aliased source. ID 0 reserves storage;
        // it is no SSA value. A real constant with zero bits still has a nonzero SPIR-V ID.
        missing = value == rs.vreg.end() || !value->second;
        const auto mark = rs.vreg_source_marks.find(operand.value);
        return missing || (mark != rs.vreg_source_marks.end() && mark->second.hard &&
                           !vector_word_defined_in_exec(rs, mark->second, rs.exec));
    }
    if (operand.kind == OperandKind::SGPR ||
        (operand.kind == OperandKind::Special && operand.value >= 106 && operand.value <= 124)) {
        word = {PlaceholderFile::Scalar, operand.value};
        missing = !rs.sreg.contains(operand.value) && !rs.sreg_input.contains(operand.value);
        // Existing mask-domain reads and their physical-word conversion keep their own guards.
        if (missing &&
            (rs.sreg_bool.contains(operand.value) || rs.sreg_bool.contains(operand.value - 1)))
            return false;
        return sreg_word_may_be_fabricated(rs, operand.value) &&
               !sreg_word_blanket_only(rs, operand.value);
    }
    if (operand.kind == OperandKind::Special && operand.value == 253) {
        word = {PlaceholderFile::Scc};
        missing = !rs.scc;
        return missing || (rs.scc_merge_placeholder && rs.scc_loop_blanket.empty());
    }
    return false;
}

// The back edge of the register-index waterfall that holds the reader, when prosper runs that loop
// once for each invocation. A lane leaves the hardware loop in the iteration that serves it, so
// nothing it wrote there can reach the same lane's body again.
struct ClosedLoop {
    uint32_t read_pc = UINT32_MAX, latch_pc = UINT32_MAX;
};
ClosedLoop closed_index_waterfall(const SpirvCompute& b, const Rdna2Inst& in,
                                  const std::vector<Rdna2Inst>& program) {
    if (in.fmt != Rdna2Format::VOP1 || in.opcode != kVop1OpcodeMovrelsB32 ||
        !scalar_scope_local_index_waterfall(b, in))
        return {};
    const uint32_t read = local_index_waterfall_read_pc(program, in);
    if (read == UINT32_MAX) return {};
    return {read, local_index_waterfall_latch(program, read)};
}

void retain_dropped_definition(PlaceholderRoots& roots, const detail::PlaceholderOriginTrace& trace,
                               uint32_t pc, PlaceholderWord word, const ClosedLoop& loop = {}) {
    const auto& ins = trace.program.instructions;
    const auto at =
        std::find_if(ins.begin(), ins.end(), [&](const auto& in) { return in.pc == pc; });
    if (at == ins.end()) return;
    std::vector<uint32_t> work = trace.predecessors[at - ins.begin()];
    std::set<uint32_t> seen;
    while (!work.empty()) {
        const auto index = work.back();
        work.pop_back();
        if (!seen.insert(index).second) continue;
        if (seen.size() > 100000) {
            roots.insert({PlaceholderOrigin::TraceBudget, word, pc});
            return;
        }
        if (trace.writes(ins[index], word)) {
            // A real write reached this read, but the lowering discarded its value. Its input
            // being arbitrary does not permit replacing the computed result with storage zero.
            roots.insert({PlaceholderOrigin::LostDefinition, word, ins[index].pc});
            return;
        }
        for (const auto predecessor : trace.predecessors[index])
            if (ins[index].pc != loop.read_pc || ins[predecessor].pc != loop.latch_pc)
                work.push_back(predecessor);
    }
}

bool inactive_destination_is_retained(const SpirvCompute& b, const RegState& rs,
                                      const Rdna2Inst& in, int reg) {
    // Ordinary predicated writes retain an SSA word, not the WRITELANE slot representation.
    if (rs.vgpr_lane_slots.contains(reg) || rs.vgpr_lane_mask_slots.contains(reg)) return false;
    const auto value = rs.vreg.find(reg);
    // NOP can reserve an entry without assigning an SSA value. vreg_old returns that zero ID
    // verbatim, so only an absent entry may use its canonical placeholder fallback.
    if (value != rs.vreg.end()) return value->second != 0;
    const auto* program = rs.placeholder_origin_program ? rs.placeholder_origin_program.get()
                                                        : b.placeholder_origin_program.get();
    if (!program) return false;
    PlaceholderRoots dropped;
    retain_dropped_definition(dropped, detail::PlaceholderOriginTrace(*program), in.pc,
                              {PlaceholderFile::Vector, reg},
                              closed_index_waterfall(b, in, program->instructions));
    // A never-written word can keep its existing placeholder outside EXEC. A reaching computed
    // value whose SSA was discarded cannot: replacing that value with zero loses real state.
    return dropped.empty();
}
}   // namespace

bool refuse_arbitrary_placeholder_operand(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                                          const Operand& operand, bool* ok) {
    if (!arbitrary_placeholder_retry_active() || b.is_fragment_packet()) return false;
    PlaceholderWord word;
    bool missing = false;
    if (!hard_operand(rs, operand, word, missing)) return false;
    // The marks may call a word hard only because they forgot a fact. Where the analysis proves the
    // guest's word, a VGPR that prosper holds an SSA value of is that word (emission_facts.hpp). The
    // trace below walks the program once per read; a proven one needs it only to be counted.
    const bool proven = !missing && operand.kind == OperandKind::VGPR &&
                        ir::analysis::hard_read_proven(in, operand.value, readfirst_routes(b));
    if (proven && !ir::analysis::WordFactCensus::active()) return false;
    const auto* program = rs.placeholder_origin_program ? rs.placeholder_origin_program.get()
                                                        : b.placeholder_origin_program.get();
    PlaceholderRoots roots;
    if (program) {
        const detail::PlaceholderOriginTrace trace(*program);
        roots = trace.before(in.pc, {word});
        if (missing && placeholder_roots_are_unloaded(roots))
            retain_dropped_definition(roots, trace, in.pc, word);
    } else {
        roots.insert({PlaceholderOrigin::UnknownLaunch, word});
    }
    if (placeholder_roots_are_unloaded(roots)) return false;
    if (proven) {
        ir::analysis::word_census_hard_read(in.pc, operand.value);
        return false;
    }
    return reject_input(b, in, word, roots, ok);
}

bool refuse_arbitrary_placeholder_lane_read(SpirvCompute& b, const RegState& rs,
                                            const Rdna2Inst& in, bool& ok) {
    if (!arbitrary_placeholder_retry_active() || b.is_fragment_packet() ||
        !vector_lane_read_marks(rs, in).hard)
        return false;
    const auto* program = rs.placeholder_origin_program ? rs.placeholder_origin_program.get()
                                                        : b.placeholder_origin_program.get();
    const int reg = in.src[0].value;
    PlaceholderRoots roots;
    PlaceholderWord word{PlaceholderFile::Vector, reg};
    if (program) {
        const detail::PlaceholderOriginTrace trace(*program);
        const bool spill = rs.vgpr_lane_slots.contains(reg) ||
                           rs.vgpr_lane_mask_slots.contains(reg) ||
                           (!rs.vreg.contains(reg) && trace.writelane_destinations.contains(reg));
        const int lane = in.src[1].kind == OperandKind::InlineInt ? in.src[1].value : -1;
        if (spill) word = {PlaceholderFile::Spill, reg, lane};
        roots = trace.before(in.pc, {word});
    } else {
        roots.insert({PlaceholderOrigin::UnknownLaunch, word});
    }
    if (placeholder_roots_are_unloaded(roots)) return false;
    return reject_input(b, in, word, roots, &ok);
}

bool refuse_arbitrary_placeholder_export(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                                         bool& ok) {
    if (!arbitrary_placeholder_retry_active() || in.fmt != Rdna2Format::EXP) return false;
    // Exports read the register map directly instead of going through operand_bits.
    for (uint32_t k = 0; k < in.n_src; ++k) {
        const uint32_t components = in.exp_compr ? (3u << (2u * k)) : (1u << k);
        if ((in.exp_en & components) &&
            refuse_arbitrary_placeholder_operand(b, rs, in, in.src[k], &ok))
            return true;
    }
    return false;
}
namespace {
// A load that fills whole registers in each active lane; the others keep the old word.
// CONFIDENCE: HIGH -- ISA 70648 MUBUF 0x00-0x03 and 0x08-0x0f; the D16 forms keep half of it.
bool load_replaces_active_words(const Rdna2Inst& in) {
    const bool buffer_load = in.fmt == Rdna2Format::MUBUF && !in.mubuf_lds &&
                             (in.opcode <= 0x03 || (in.opcode >= 0x08 && in.opcode <= 0x0f));
    return ((buffer_load || in.fmt == Rdna2Format::MIMG) &&
            vector_write_completes_active_word(in)) ||
           vector_read_completes_active_word(in);
}
}   // namespace

bool refuse_arbitrary_placeholder_old_destination(SpirvCompute& b, const RegState& rs,
                                                  const Rdna2Inst& in, bool& ok) {
    if (!arbitrary_placeholder_retry_active() || b.is_fragment_packet() ||
        vector_write_leaves_old_word(in, rs.vector_native_interpolation) ||
        !vector_write_depends_on_old_word(in, !rs.exec_narrowed) ||
        rdna2_instruction_effects(in).lane_flow == Rdna2LaneFlow::WriteLane)
        return false;
    const bool native_interpolation = rs.vector_native_interpolation &&
                                      in.fmt == Rdna2Format::VINTRP &&
                                      (in.opcode == 1 || in.opcode == 2);
    const bool lane_wise = !in.has_modifier && !in.has_dpp &&
                           (rdna2_valu_lane_mapped(in.fmt, in.opcode) == Rdna2Answer::Yes ||
                            // V_MOVRELS chooses its source with M0; its VDST is an ordinary one.
                            rdna2_instruction_effects(in).m0_relative == Rdna2M0Relative::Source);
    const bool inactive_only =
        (native_interpolation || lane_wise || load_replaces_active_words(in)) &&
        !vector_write_depends_on_old_word(in, /*full_exec=*/true);
    // Partial words and accumulators consume the old word in active lanes. Pure inactive-lane
    // preservation keeps its existing placeholder and Hard outside-EXEC marks; the later reader
    // must still stay inside the actual complete writer's cohort. It supplies no missing input.
    // Lane-slot writers preserve their slot map, not ordinary SSA.
    bool refused = false;
    const int maximum = b.allocated_vgprs ? static_cast<int>(b.allocated_vgprs - 1) : 255;
    for_each_possible_vector_write(in, maximum, [&](int reg) {
        if (refused || (inactive_only && inactive_destination_is_retained(b, rs, in, reg))) return;
        refused = refuse_arbitrary_placeholder_operand(b, rs, in, {OperandKind::VGPR, reg}, &ok);
    });
    return refused;
}
namespace {
void note_vector_source(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in, int reg) {
    const auto value = rs.vreg.find(reg);
    if (value != rs.vreg.end())
        note_zero_seeded_read(b, in, PlaceholderFile::Vector, reg, value->second);
    else if (!b.is_fragment_packet())
        note_missing_register_read(b, in, PlaceholderFile::Vector, reg);
}
}   // namespace

uint32_t read_vector_for_arbitrary_retry(SpirvCompute& b, RegState& rs, const Rdna2Inst& in,
                                         int reg, bool& ok) {
    if (refuse_arbitrary_placeholder_operand(b, rs, in, {OperandKind::VGPR, reg}, &ok))
        return b.uconst(0);
    if (vgpr_is_only_lane_slots(b, rs, reg)) refuse_lane_slot_vector_read(b, in, ok);
    note_vector_source(b, rs, in, reg);
    return vreg_old(b, rs, reg);
}

uint32_t read_mimg_source_for_arbitrary_retry(SpirvCompute& b, RegState& rs, const Rdna2Inst& in,
                                              int reg, bool& ok) {
    if (refuse_arbitrary_placeholder_operand(b, rs, in, {OperandKind::VGPR, reg}, &ok))
        return b.uconst(0);
    if (vgpr_is_only_lane_slots(b, rs, reg)) refuse_lane_slot_vector_read(b, in, ok);
    note_vector_source(b, rs, in, reg);
    return read_mimg_source_word(b, rs, reg);
}
}   // namespace prosper::gpu
