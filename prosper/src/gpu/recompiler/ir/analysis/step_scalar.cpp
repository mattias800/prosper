// step_scalar.cpp -- the shared step-builder operations, and the steps of SOP* and SMEM.
#include "gpu/recompiler/ir/analysis/step_builder.hpp"

#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <utility>

namespace prosper::gpu::ir::analysis {

StepProgram build_steps(std::span<const Rdna2Inst> ins, const StepOptions& options) {
    StepBuilder builder(options);
    builder.mention_slots(ins);
    for (; !ins.empty(); ins = ins.subspan(1)) builder.add(ins);
    return builder.finish();
}

void StepBuilder::add(std::span<const Rdna2Inst> rest) {
    rest_ = rest;
    const Rdna2Inst& in = rest.front();
    program_.steps.push_back({static_cast<uint32_t>(program_.reads.size()), 0,
                              static_cast<uint32_t>(program_.writes.size()), 0,
                              // Three names a step: its result, VCC and EXEC. 1 is kEntryMask.
                              static_cast<uint32_t>(4 * program_.steps.size() + 2), false});
    const Rdna2InstructionEffects& row = rdna2_instruction_effects(in);
    // CONFIDENCE: HIGH -- fail closed: no row, or a row that only names the instruction, says
    // nothing about what it writes.
    switch (row.status) {
        case Rdna2EffectsStatus::Unknown:
        case Rdna2EffectsStatus::Reserved:
        case Rdna2EffectsStatus::Unmodeled: unknown(); break;
        case Rdna2EffectsStatus::Known:
            in.fmt == Rdna2Format::SMEM ? scalar_memory(in, row) : scalar(in, row);
            break;
        case Rdna2EffectsStatus::Valu: vector(in, row); break;
        case Rdna2EffectsStatus::Memory: memory(in, row); break;
    }
    Step& step = program_.steps.back();
    step.read_count = static_cast<uint32_t>(program_.reads.size()) - step.first_read;
    step.write_count = static_cast<uint32_t>(program_.writes.size()) - step.first_write;
    const bool per_lane =
        row.status == Rdna2EffectsStatus::Valu || row.status == Rdna2EffectsStatus::Memory;
    step.lanes_first = per_lane && step.read_count &&
                       program_.reads[step.first_read].word == kExecWord &&
                       program_.reads[step.first_read].every_lane;
    step.any_exec_will_do = step.lanes_first && !options_.as_good_as_exec;
}

StepProgram StepBuilder::finish() {
    program_.words.seal();
    return std::move(program_);
}

WordRead& StepBuilder::read(WordRead read) {
    program_.words.mention(read.word);
    if (read.pair_hi != kNoWord) program_.words.mention(read.pair_hi);
    if (read.whole != kNoWord) program_.words.mention(read.whole);
    program_.reads.push_back(read);
    return program_.reads.back();
}

void StepBuilder::read_defined(WordId first, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i)
        read({.word = first == kUnknownWord ? kUnknownWord : static_cast<WordId>(first + i),
              .must_be_defined = true});
}

void StepBuilder::read_resource(WordId first, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i)
        read({.word = first == kUnknownWord ? kUnknownWord : static_cast<WordId>(first + i),
              .resource = true});
}

void StepBuilder::read_mask(WordId low) {
    read({.word = low, .pair_hi = wave64() ? static_cast<WordId>(low + 1) : kNoWord});
}

// EXEC must be Defined outright, not "whenever some lane is active": where prosper's EXEC is empty
// and the genuine one is not, hardware writes lanes prosper does not.
void StepBuilder::read_exec() {
    read_mask(kExecWord);
    program_.reads.back().every_lane = true;
}

void StepBuilder::read_scalar_operand(const Operand& operand, uint32_t words) {
    if (words == UINT32_MAX || !words) return;   // the instruction has no such source
    WordId first = kUnknownWord;
    switch (operand.kind) {
        case OperandKind::None:
        case OperandKind::InlineInt:
        case OperandKind::InlineFloat:
        case OperandKind::Literal: return;
        case OperandKind::VGPR: break;   // no scalar instruction has one
        case OperandKind::SGPR: first = scalar_word(operand.value); break;
        case OperandKind::Special:
            if (operand.value == kNullWord || (is_window_base(operand) && words == 2)) return;
            if (operand.value == 251) return read_mask(kVccWord);   // VCCZ
            if (operand.value == 252) return read_exec();   // EXECZ
            if (operand.value == 253) return read_word(kSccWord);
            first = scalar_word(operand.value);
            break;
    }
    if (first == kUnknownWord || first + words > kSccWord) {
        read_word(kUnknownWord);
    } else if (words == 2) {
        read({.word = first, .pair_hi = static_cast<WordId>(first + 1)});
    } else {
        for (uint32_t i = 0; i < words; ++i) read_word(static_cast<WordId>(first + i));
    }
}

void StepBuilder::write(WordWrite write) {
    if (options_.guest_words) {
        write.half = Domain::Data;
        // What prosper keeps of VCC is not asked: the guest has the dword.
        if (write.held == Held::DwordsIfDefined) write.held = Held::BySource;
    }
    program_.words.mention(write.word);
    program_.writes.push_back(write);
}

void StepBuilder::write_scalar(int number, uint32_t words, WordWrite shape) {
    for (uint32_t i = 0; i < words; ++i) {
        const int target = number + static_cast<int>(i);
        if (target == kNullWord || target < 0 || target >= kSccWord) continue;
        shape.word = static_cast<WordId>(target);
        if (words == 2 && wave64()) shape.half = i ? Domain::MaskHi : Domain::MaskLo;
        // EXEC is one Bool per lane whatever it was written from.
        if (target >= kExecWord) shape.held = Held::Bool;
        write(shape);
    }
}

void StepBuilder::write_vgprs(int first, uint32_t count, WriteRule rule, bool loaded) {
    for (uint32_t i = 0; i < count; ++i) {
        const WordId word = vgpr_word(first + static_cast<int>(i));
        if (word == kUnknownWord) continue;
        write({.word = word, .rule = rule, .loaded = loaded});
        write_halves(word, word, rule, loaded);
        write_lane_slots(word, word, rule, loaded);
    }
}

void StepBuilder::write_halves(WordId first, WordId last, WriteRule rule, bool loaded) {
    if (rule == WriteRule::LanePartial)
        rule = WriteRule::OfWhole;   // an accumulator reads all of it
    for (WordId half : program_.words.slots())
        if (is_vgpr_half(half) && half_vgpr(half) >= first && half_vgpr(half) <= last)
            write({.word = half, .rule = rule, .loaded = loaded});
}

void StepBuilder::write_half(int vgpr, int half, bool loaded) {
    const WordId word = vgpr_word(vgpr);
    if (word == kUnknownWord) return unknown();
    write({.word = vgpr_half(word, half), .rule = WriteRule::LaneComplete, .loaded = loaded});
    write({.word = word, .rule = WriteRule::BothHalves, .loaded = loaded});   // after its half
    write_lane_slots(word, word, WriteRule::LanePartial, loaded);
}

// What prosper keeps of a scalar result; AGENTS.md has the list in words. `scalar_write_is_b64_mask`
// is the lowering's own classification of the 64-bit results that are lane masks: each keeps the
// Bool, and the three below may keep the dwords too. Of any other 64-bit result the dwords are kept.
// CONFIDENCE: HIGH -- read from ir/lower/sop1_b64_mask_routes.cpp, sop2_b64_routes.cpp and
// sop2_cselect_routes.cpp. Where a route keeps dwords only in some stages, the answer is the Bool.
void StepBuilder::hold_result(const Rdna2Inst& in, const Rdna2InstructionEffects& row,
                              WordWrite& result) const {
    if (!wave64()) return;
    const auto is_constant = [&](uint32_t k) { return in.src[k].kind == OperandKind::InlineInt; };
    const auto is_literal = [&](uint32_t k) { return in.src[k].kind == OperandKind::Literal; };
    const bool to_vcc = in.dst.value == kVccWord || in.dst.value == kVccWord + 1;
    if (row.sdst_dwords == 1) {
        // Sop2Lowering::route_vcc_half_b32_logical: the dword when both sources are proved, else
        // the lanes of that half in the Bool.
        const bool logical = in.fmt == Rdna2Format::SOP2 && in.opcode >= 0x0e &&
                             in.opcode <= 0x1c && !(in.opcode & 1u);
        if (!to_vcc || !logical) return;
        result.half = in.dst.value == kVccWord ? Domain::MaskLo : Domain::MaskHi;
        result.held = std::ranges::binary_search(options_.bool_vcc_halves, in.pc)
                          ? Held::Bool
                          : Held::DwordsIfDefined;
        return;
    }
    if (!scalar_write_is_b64_mask(in, in.dst.value)) {
        // route_bfe_u64 keeps VCC's dwords only when every source is proved.
        if (to_vcc && in.fmt == Rdna2Format::SOP2 && in.opcode == kSop2OpcodeBfeU64)
            result.held = options_.vcc_dwords_need_proof ? Held::Bool : Held::DwordsIfDefined;
        return;
    }
    result.held = Held::Bool;
    if (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64) {
        result.held = is_literal(0) ? Held::BySource : Held::Copied;
    } else if (in.fmt == Rdna2Format::SOP2 && in.opcode == 0x0b) {   // s_cselect_b64
        result.held = is_literal(0) || is_literal(1) ? Held::BySource : Held::Selected;
    } else if (in.fmt == Rdna2Format::SOP2 && in.opcode == kSop2OpcodeBfmB64 && !to_vcc) {
        // record_s_bfm_b64_scalar_data
        const auto has_dword = [&](uint32_t k) {
            return is_constant(k) || is_literal(k) || in.src[k].kind == OperandKind::SGPR ||
                   (in.src[k].kind == OperandKind::Special && in.src[k].value == kNullWord);
        };
        if (!has_dword(0) || !has_dword(1)) return;
        result.held = Held::DwordsIfProved;
        result.also_bool = true;
    }
}

void StepBuilder::scalar(const Rdna2Inst& in, const Rdna2InstructionEffects& row) {
    // CONFIDENCE: MED -- s_subvector_loop_begin/end run the body once per EXEC half; a lane set
    // here means one EXEC value, so nothing that follows can be stated in them.
    if (row.exec == Rdna2ExecEffect::SubvectorLoop) return unknown();
    const bool updates_exec = row.exec != Rdna2ExecEffect::None;
    const bool reads_exec = updates_exec || (row.implicit_reads & kRdna2ImplicitExec);
    if (reads_exec)   // first: SAVEEXEC's destination depends on this read only
        row.sdst_dwords == 1 && updates_exec ? void(read({.word = kExecWord, .every_lane = true}))
                                             : read_exec();
    if (row.scc_read != Rdna2SccRead::None || (row.implicit_reads & kRdna2ImplicitScc))
        read_word(kSccWord);
    if (row.implicit_reads & kRdna2ImplicitVcc) read_mask(kVccWord);
    if (row.implicit_reads & kRdna2ImplicitM0) read_word(kM0Word);
    // The SGPR a relative read selects is not known here. A relative destination reads M0.
    const bool from_m0 =
        row.m0_relative == Rdna2M0Relative::Source || row.m0_relative == Rdna2M0Relative::Both;
    const bool to_m0 =
        row.m0_relative == Rdna2M0Relative::Destination || row.m0_relative == Rdna2M0Relative::Both;
    if (from_m0) read_word(kUnknownWord);
    if (to_m0) read_word(kM0Word);
    // CONFIDENCE: MED -- s_getreg_b32 reads hardware state prosper does not keep, and s_getpc_b64
    // leaves neither dword (Sop1Lowering::route_getpc_b64): only a folded table load may use it.
    if ((in.fmt == Rdna2Format::SOPK && in.opcode == 0x12) ||
        (in.fmt == Rdna2Format::SOP1 && in.opcode == 0x1f))
        read_word(kUnknownWord);
    if (!from_m0)
        for (uint32_t k = 0; k < in.n_src; ++k)
            if (in.fmt != Rdna2Format::SOPP)
                read_scalar_operand(in.src[k], scalar_alu_source_words(in, k));
    if (const uint32_t old = scalar_implicit_destination_read_width(in))
        read_scalar_operand(in.dst, old);

    WordWrite result;
    result.first_read_only = row.exec == Rdna2ExecEffect::SaveExec;
    hold_result(in, row, result);
    if (to_m0) {
        result.rule = WriteRule::MayWrite;
        result.word = scalar_word(in.dst.value);
        result.last = kSgprWords - 1;
        if (result.word < kSgprWords) write(result);
    } else if (row.sdst_dwords &&
               (in.dst.kind == OperandKind::SGPR || in.dst.kind == OperandKind::Special)) {
        write_scalar(in.dst.value, row.sdst_dwords, result);
    }
    if (updates_exec) {
        WordWrite exec{.held = Held::Bool};
        write_scalar(kExecWord, row.sdst_dwords == 1 ? 1 : 2, exec);
    }
    if (row.implicit_writes & kRdna2ImplicitScc) write({.word = kSccWord});
    if (row.implicit_writes & kRdna2ImplicitVcc) write_scalar(kVccWord, 2, {});
    if (row.implicit_writes & kRdna2ImplicitM0) write({.word = kM0Word});
}

// CONFIDENCE: HIGH -- a load's words are the memory at its address, so an address prosper does not
// hold loads a word it does not hold. S_BUFFER_LOAD checks its offset against the descriptor and
// loads zero outside, so an arbitrary one gives a value hardware could have loaded (ADR 0038, #5193).
// A descriptor and an address never qualify.
void StepBuilder::scalar_memory(const Rdna2Inst& in, const Rdna2InstructionEffects& row) {
    const uint32_t results = rdna2_smem_destination_dwords(in);
    if (!results) return;
    if (row.smem != Rdna2ScalarMemory::Load && row.smem != Rdna2ScalarMemory::Atomic) {
        read_word(kUnknownWord);   // scratch, a timer, a wave id: nothing prosper holds
    } else {
        read_resource(in.n_src ? scalar_word(in.src[0].value) : kUnknownWord,
                      rdna2_smem_address_dwords(in.opcode));
        const Operand& offset = in.src[1];
        const bool register_offset =
            in.n_src > 1 && (offset.kind == OperandKind::SGPR ||
                             (offset.kind == OperandKind::Special && offset.value != kNullWord));
        const bool bounded = in.opcode >= 0x08 && in.opcode <= 0x0c;
        if (register_offset && bounded) read_word(scalar_word(offset.value));
        if (register_offset && !bounded) read_defined(scalar_word(offset.value), 1);
        if (row.smem == Rdna2ScalarMemory::Atomic)   // the compare-swap forms read twice as much
            read_defined(scalar_word(in.dst.value), 2 * results);
    }
    for (uint32_t i = 0; i < results; ++i) {
        const int target = in.dst.value + static_cast<int>(i);
        if (target != kNullWord && target >= 0 && target < kSccWord)
            write({.word = static_cast<WordId>(target), .loaded = true});
    }
}

}   // namespace prosper::gpu::ir::analysis
