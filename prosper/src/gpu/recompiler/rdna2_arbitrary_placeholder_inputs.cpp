// A new arbitrary admission cannot expose an unrelated missing hardware input as zero.
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/ir/analysis/emission_facts.hpp"
#include "gpu/recompiler/ir/analysis/value_uses.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"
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
#include "gpu/recompiler/rdna2_proved_words.hpp"
#include "gpu/recompiler/rdna2_readfirst_route.hpp"
#include "gpu/recompiler/rdna2_lost_scalar_words.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace prosper::gpu {
namespace {
bool reject_input(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                  const PlaceholderWord& read, const PlaceholderRoots& roots, bool* ok) {
    b.diagnostic.placeholder_origins =
        std::make_shared<const std::string>(format_placeholder_origins(roots));
    b.stage_reject_pc = in.pc;
    b.stage_reject_reason = "hard-placeholder-read";
    const char* file = read.file == PlaceholderFile::Scalar   ? "s"
                       : read.file == PlaceholderFile::Vector ? "v"
                       : read.file == PlaceholderFile::Spill  ? "spill-v"
                                                              : "scc";
    std::string known;
    if (const auto mark = rs.vreg_source_marks.find(read.reg);
        read.file == PlaceholderFile::Vector && mark != rs.vreg_source_marks.end())
        known = " known in" +
                (mark->second.outside_exec ? describe_exec_chain(rs, mark->second.outside_exec)
                                           : std::string(" no EXEC")) +
                ", read under" + describe_exec_chain(rs, rs.exec);
    log_recompile_diagnostic(
        b.diagnostic, "hard-placeholder-read", "alu",
        "pc=%u read=%s%s%s an arbitrary retry still requires every real input", in.pc, file,
        read.file == PlaceholderFile::Scc ? "" : std::to_string(read.reg).c_str(), known.c_str());
    if (ok) *ok = false;
    return true;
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

// The first V_WRITELANE of `reg` found walking back from `pc`, through writes that may have left lanes
// alone; UINT32_MAX when none reaches it. Prosper keeps such a lane apart from the register's SSA word
// (RegState::vgpr_lane_slots), so a lane no later write covered does not hold the guest's value.
// Not to be asked of a register whose lanes the module keeps whole (rdna2_whole_lane_vgprs.hpp).
uint32_t reaching_lane_write(const detail::PlaceholderOriginTrace& trace,
                             const std::vector<Rdna2Inst>& program, uint32_t pc, int reg) {
    if (!trace.writelane_destinations.contains(reg)) return UINT32_MAX;
    const auto at = std::ranges::find(program, pc, &Rdna2Inst::pc);
    if (at == program.end()) return UINT32_MAX;
    std::vector<uint32_t> work = trace.predecessors[at - program.begin()];
    std::vector<bool> seen(program.size());
    while (!work.empty()) {
        const uint32_t index = work.back();
        work.pop_back();
        if (seen[index]) continue;
        seen[index] = true;
        const Rdna2Inst& in = program[index];
        if (in.dst.kind == OperandKind::VGPR && in.dst.value == reg &&
            rdna2_instruction_effects(in).lane_flow == Rdna2LaneFlow::WriteLane)
            return in.pc;
        work.insert(work.end(), trace.predecessors[index].begin(), trace.predecessors[index].end());
    }
    return UINT32_MAX;
}

bool inactive_destination_is_retained(const SpirvCompute& b, const RegState& rs,
                                      const Rdna2Inst& in, int reg) {
    // The lanes of a spill register that this write leaves alone keep scalars that its SSA word does
    // not hold. Whoever reads one of them is refused there: an ordinary read by reaching_lane_write,
    // V_READLANE because the write ended the spill array.
    if (rs.vgpr_lane_slots.contains(reg) || rs.vgpr_lane_mask_slots.contains(reg))
        return b.is_fragment;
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
// PRIM_MASK that the program only carries around: its value reaches no use but the interpolation the
// host does with its own (ir/analysis/value_uses.hpp). refuse_launch_system_read asks the same of
// the finished module.
bool unused_prim_mask(const SpirvCompute& b, const PlaceholderOriginProgram& program,
                      const Rdna2Inst& in, const PlaceholderWord& word,
                      const PlaceholderRoots& roots) {
    if (word.file != PlaceholderFile::Scalar || roots.empty() ||
        !std::ranges::all_of(roots, [&](const auto& root) {
            return root.origin == PlaceholderOrigin::LaunchInput &&
                   root.word.file == PlaceholderFile::Scalar && root.word.reg == program.prim_mask;
        }))
        return false;
    const auto at = std::ranges::find(program.instructions, in.pc, &Rdna2Inst::pc);
    if (at == program.instructions.end()) return false;
    const ir::analysis::ValueUses uses(program.instructions, {b.wave_size});
    return !uses.reads_value(static_cast<uint32_t>(at - program.instructions.begin()),
                             static_cast<ir::analysis::WordId>(word.reg));
}

// PlaceholderOriginTrace::before names a word whose trace ends in no root at the read itself.
bool trace_found_no_root(const PlaceholderRoots& roots, const PlaceholderWord& word, uint32_t pc) {
    return roots.size() == 1 &&
           *roots.begin() == PlaceholderRoot{PlaceholderOrigin::LostDefinition, word, pc};
}
bool reads_arbitrary_scalars(const PlaceholderOriginProgram& program, uint32_t pc) {
    return program.observations && program.observations->arbitrary_scalar_reads.contains(pc);
}
}   // namespace

bool refuse_arbitrary_placeholder_operand(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                                          const Operand& operand, bool* ok) {
    if (!arbitrary_placeholder_retry_active() || b.is_fragment_packet()) return false;
    PlaceholderWord word;
    bool missing = false;
    if (!hard_operand(rs, operand, word, missing)) return false;
    if (&operand == &in.src[1] && select_takes_known_word(rs, in)) return false;
    // The marks may call a word hard only because they forgot a fact. Where the analysis proves the
    // guest's word, a VGPR that prosper holds an SSA value of is that word (emission_facts.hpp). The
    // trace below walks the program once per read; a proven one needs it only to be counted.
    const bool proven = !missing && operand.kind == OperandKind::VGPR &&
                        ir::analysis::hard_read_proven(in, operand.value, emitted_routes(b));
    if (proven && !ir::analysis::WordFactCensus::active()) return false;
    // The trace below asks what any lane may hold. The analysis asks it of the lanes that are read.
    if (!proven && !missing && operand.kind == OperandKind::VGPR &&
        arbitrary_at_worst(b, rs, in).contains(operand.value))
        return false;
    const auto* program = rs.placeholder_origin_program ? rs.placeholder_origin_program.get()
                                                        : b.placeholder_origin_program.get();
    PlaceholderRoots roots;
    if (program) {
        const detail::PlaceholderOriginTrace trace(*program);
        roots = trace.before(in.pc, {word});
        // Every definition that reaches the read is the guest's. What may still be unfixed is which
        // lanes took part, and the analysis says that this is all there is to doubt.
        if (!missing && trace_found_no_root(roots, word, in.pc) &&
            (word.file == PlaceholderFile::Vector
                 ? rs.vreg_source_marks.at(word.reg).arbitrary
                 : reads_arbitrary_scalars(*program, in.pc)))
            return false;
        if (missing && placeholder_roots_are_unloaded(roots))
            retain_dropped_definition(roots, trace, in.pc, word);
        if (b.is_fragment && !proven && word.file == PlaceholderFile::Vector &&
            !(b.whole_lane_vgprs.contains(word.reg) && rs.vreg.contains(word.reg)))
            if (const uint32_t pc =
                    reaching_lane_write(trace, program->instructions, in.pc, word.reg);
                pc != UINT32_MAX)
                roots.insert({PlaceholderOrigin::LostDefinition, word, pc});
    } else {
        roots.insert({PlaceholderOrigin::UnknownLaunch, word});
    }
    if (placeholder_roots_are_unloaded(roots) ||
        (program && unused_prim_mask(b, *program, in, word, roots)))
        return false;
    if (proven) {
        ir::analysis::word_census_hard_read(in.pc, operand.value);
        return false;
    }
    return reject_input(b, rs, in, word, roots, ok);
}

bool arbitrary_scalar_numbers(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in) {
    if (!arbitrary_placeholder_retry_active() || b.is_fragment_packet()) return false;
    const auto* program = rs.placeholder_origin_program ? rs.placeholder_origin_program.get()
                                                        : b.placeholder_origin_program.get();
    if (!program) return false;
    const detail::PlaceholderOriginTrace trace(*program);
    return std::all_of(in.src, in.src + in.n_src, [&](const Operand& operand) {
        PlaceholderWord word;
        bool missing = false;
        const bool hard = hard_operand(rs, operand, word, missing);
        if (missing ||
            (word.file == PlaceholderFile::Scalar &&
             (rs.sreg_bool.contains(operand.value) || scalar_word_lost(rs, operand.value))))
            return false;
        if (hard) return placeholder_roots_are_unloaded(trace.before(in.pc, {word}));
        // What only a loop header assumed is checked at that loop's back edge.
        if (word.file == PlaceholderFile::Scc)
            b.loop_blanket_roots_read.insert(rs.scc_loop_blanket.begin(),
                                             rs.scc_loop_blanket.end());
        return word.file != PlaceholderFile::Scalar ||
               scalar_words_defined_in_loop(b, rs, {operand});
    });
}

bool admit_arbitrary_scalar_pair_mask(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in) {
    if (!b.is_compute) return false;
    for (uint32_t k = 0; k < in.n_src; ++k) {
        const Operand& source = in.src[k];
        const bool pair = source.kind == OperandKind::SGPR ||
                          (source.kind == OperandKind::Special && source.value == 106);
        if (pair && (scalar_word_lost(rs, source.value) || scalar_word_lost(rs, source.value + 1)))
            return false;
    }
    const auto* const program = b.placeholder_origin_program.get();
    auto roots = fresh_placeholder_roots(rs, in, program);
    if (program && reads_arbitrary_scalars(*program, in.pc) &&
        std::ranges::all_of(roots, [&](const PlaceholderRoot& root) {
            return root.origin == PlaceholderOrigin::LostDefinition && root.pc == in.pc;
        }))
        roots = {{PlaceholderOrigin::Unloaded, {PlaceholderFile::Scalar, in.src[0].value}, in.pc}};
    return admit_arbitrary_placeholder_read(b, in.pc, ArbitraryPlaceholderRead::FreshMask, roots);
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
        if (spill && lane >= 0 && !rs.lost_slots.contains({reg, lane}) &&
            trace_found_no_root(roots, word, in.pc) && reads_arbitrary_scalars(*program, in.pc))
            return false;
    } else {
        roots.insert({PlaceholderOrigin::UnknownLaunch, word});
    }
    if (placeholder_roots_are_unloaded(roots)) return false;
    return reject_input(b, rs, in, word, roots, &ok);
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
    const bool lane_wise =
        !in.has_modifier &&
        (reads_active_lanes_only(in) ||
         (!in.has_dpp && (rdna2_valu_lane_mapped(in.fmt, in.opcode) == Rdna2Answer::Yes ||
                          // V_MOVRELS chooses its source with M0; its VDST is an ordinary one.
                          rdna2_instruction_effects(in).m0_relative == Rdna2M0Relative::Source)));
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
