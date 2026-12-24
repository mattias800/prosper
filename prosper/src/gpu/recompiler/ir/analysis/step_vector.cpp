// step_vector.cpp -- the steps of VOP1, VOP2, VOPC, VOP3 and VOP3P.
#include "gpu/recompiler/ir/analysis/spill_slots.hpp"
#include "gpu/recompiler/ir/analysis/step_builder.hpp"
#include "gpu/recompiler/ir/analysis/vgpr_halves.hpp"

#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <algorithm>

namespace prosper::gpu::ir::analysis {

void StepBuilder::vector_sources(const Rdna2Inst& in, const Rdna2InstructionEffects& row) {
    const bool any_lane =
        row.lane_flow == Rdna2LaneFlow::CrossLane || row.lane_flow == Rdna2LaneFlow::ReadLane;
    // DPP gives a lane SRC0 of another one. A QUAD_PERM with BOUND_CTRL=1 takes zero for a lane that
    // is off (dpp_quad_source_mask).
    const bool active_quad = in.has_dpp && in.dpp_ctrl <= 0xffu && in.dpp_bound_ctrl;
    for (uint32_t k = 0; k < in.n_src && k < 3; ++k) {
        const Operand& operand = in.src[k];
        if (operand.kind != OperandKind::VGPR) {
            const uint32_t words = scalar_alu_source_words(in, k, options_.wave_size);
            const size_t before = program_.reads.size();
            read_scalar_operand(operand, words);
            // v_mbcnt counts the bits of half a mask: the half is exactly what it wants.
            if (row.lane_flow == Rdna2LaneFlow::LaneIndex)
                for (size_t i = before; i < program_.reads.size(); ++i)
                    program_.reads[i].any_domain = true;
            continue;
        }
        const uint32_t words = rdna2_valu_vgpr_source_span(in, k);
        const int half = words == 1 && !options_.whole_vgprs ? read_half(in, k) : -1;
        for (uint32_t i = 0; i < words; ++i) {
            const WordId word = vgpr_word(operand.value + static_cast<int>(i));
            read({.word = word,
                  .every_lane = any_lane || (in.has_dpp && !active_quad && k == 0),
                  .any_active_lane = active_quad && k == 0,
                  .half = half < 0 || word == kUnknownWord ? kNoWord : vgpr_half(word, half)});
        }
    }
    if (row.implicit_reads & kRdna2ImplicitVcc) read_mask(kVccWord);
    if (row.implicit_reads & kRdna2ImplicitM0) read_word(kM0Word);
    // An undecoded second dword (a DPP or SDWA form the decoder rejects) changes the sources.
    if (in.has_modifier) read_word(kUnknownWord);
}

void StepBuilder::vector_scalar_result(const Rdna2Inst& in, const Rdna2InstructionEffects& row) {
    const Rdna2ScalarResult& result = row.scalar_result;
    int number = -1;
    switch (result.destination) {
        case Rdna2ScalarDestination::None: return;
        case Rdna2ScalarDestination::Dst: number = in.dst.value; break;
        case Rdna2ScalarDestination::Sdst: number = in.sdst.value; break;
        case Rdna2ScalarDestination::Vcc: number = kVccWord; break;
        case Rdna2ScalarDestination::Exec: number = kExecWord; break;
    }
    WordWrite shape;
    if (result.lane_mask) {
        shape.rule = WriteRule::LaneMask;
        shape.held = Held::Bool;
        return write_scalar(number, wave64() ? result.dwords : 1u, shape);
    }
    // v_readfirstlane picks a lane of EXEC; v_readlane an operand's, whatever EXEC is.
    const bool first_lane = in.fmt == Rdna2Format::VOP1 && in.opcode == 0x02;
    const bool own_lane =
        first_lane && std::ranges::binary_search(options_.own_lane_readfirsts, in.pc);
    const bool sure =
        first_lane && std::ranges::binary_search(options_.never_empty_readfirsts, in.pc);
    shape.rule = own_lane     ? WriteRule::Forget
                 : sure       ? WriteRule::SureFirstLane
                 : first_lane ? WriteRule::FirstLane
                              : WriteRule::Assign;
    write_scalar(number, result.dwords, shape);
}

void StepBuilder::vector(const Rdna2Inst& in, const Rdna2InstructionEffects& row) {
    const bool first_lane = in.fmt == Rdna2Format::VOP1 && in.opcode == 0x02;
    if (row.lane_flow == Rdna2LaneFlow::None && !row.vdst_dwords &&
        row.scalar_result.destination == Rdna2ScalarDestination::None)
        return;   // v_nop, v_pipeflush, v_clrexcp
    if (row.lane_flow == Rdna2LaneFlow::WriteLane) return write_lane(in, row);
    if (const int lane = constant_lane(in, options_.wave_size); lane >= 0)
        return read_lane_slot(in, lane);
    if (row.lane_flow != Rdna2LaneFlow::ReadLane || first_lane) read_exec();
    const size_t first_source = program_.reads.size();
    vector_sources(in, row);
    if (first_lane)   // one active lane: the FirstLane rule states which facts reach it
        for (size_t i = first_source; i < program_.reads.size(); ++i)
            program_.reads[i].every_lane = false;
    // Which VGPRs a relative access can select, or null.
    const IndexRange* selected = nullptr;
    if (options_.relative_indices)
        if (const auto known = options_.relative_indices->find(in.pc);
            known != options_.relative_indices->end())
            selected = &known->second;
    // An attribute is not a register.
    if (row.m0_relative == Rdna2M0Relative::Source && selected) {
        read_word(kM0Word);
        for (uint32_t offset = selected->first; offset <= selected->last; ++offset)
            read_word(vgpr_word(in.src[0].value + static_cast<int>(offset)));
    } else if (row.m0_relative == Rdna2M0Relative::Source && options_.allocated_vgprs) {
        // CONFIDENCE: HIGH -- ISA 70648 3.6.1: a source index past the allocation selects v0.
        // lower_allocated_movrels builds the same choice.
        read_word(kM0Word);
        read_word(vgpr_word(0));
        for (int reg = in.src[0].value; reg < static_cast<int>(options_.allocated_vgprs); ++reg)
            read_word(vgpr_word(reg));
    } else if (row.m0_relative == Rdna2M0Relative::Source ||
               row.m0_relative == Rdna2M0Relative::Both ||
               row.lane_flow == Rdna2LaneFlow::Interpolate) {
        read_word(kUnknownWord);
    }

    vector_scalar_result(in, row);
    if (!row.vdst_dwords || in.dst.kind != OperandKind::VGPR) return;
    if (rdna2_writes_m0_relative_vgpr(in)) {
        read_word(kM0Word);
        const bool swaps = row.writes_src0 && in.src[0].kind == OperandKind::VGPR;
        WordId first = vgpr_word(swaps ? std::min(in.dst.value, in.src[0].value) : in.dst.value);
        WordId last = kVgprEnd - 1;
        // A destination past the allocation is not written (the same section).
        if (options_.allocated_vgprs > static_cast<uint32_t>(in.dst.value) && !swaps)
            last = vgpr_word(static_cast<int>(options_.allocated_vgprs) - 1);
        if (row.m0_relative == Rdna2M0Relative::Destination && selected && !swaps) {
            last = static_cast<WordId>(first + selected->last);
            first = static_cast<WordId>(first + selected->first);
        }
        write({.word = first, .last = last, .rule = WriteRule::LaneMayWrite});
        write_halves(first, last, WriteRule::LaneMayWrite, false);
        return write_lane_slots(first, last, WriteRule::LanePartial, false);
    }
    if (const int half = written_half(in); half >= 0 && !options_.whole_vgprs)
        return write_half(in.dst.value, half);
    write_vgprs(in.dst.value, row.vdst_dwords,
                vector_write_depends_on_old_word(in, true) ? WriteRule::LanePartial
                                                           : WriteRule::LaneComplete);
    if (row.writes_src0 && in.src[0].kind == OperandKind::VGPR) {
        // v_swap_b32: SRC0 receives the old VDST, so both words depend on both.
        read_word(vgpr_word(in.dst.value));
        write_vgprs(in.src[0].value, row.vdst_dwords, WriteRule::LaneComplete);
    }
}

}   // namespace prosper::gpu::ir::analysis
