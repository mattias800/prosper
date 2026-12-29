// step_spill.cpp -- the steps of the instructions compilers spill with, as writes and reads of
// slot words (state_words.hpp).
//
// The rules the old model learnt one issue at a time follow from a slot being storage: any write
// of a lane slot's VGPR reaches the slot, a second spill under a narrower EXEC keeps the old lanes
// (#5560), an LDS slot is its address and not the instruction's offset, and the two halves of a
// saved mask are one mask again only when both are of the same one (#4943).
#include "gpu/recompiler/ir/analysis/spill_slots.hpp"
#include "gpu/recompiler/ir/analysis/step_builder.hpp"
#include "gpu/recompiler/ir/analysis/vgpr_halves.hpp"

#include <cstdlib>

namespace prosper::gpu::ir::analysis {

void StepBuilder::mention_slots(std::span<const Rdna2Inst> ins) {
    for (const WordId slot : options_.followed_slots) program_.words.mention(slot);
    for (size_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        if (const WordId vgpr = vgpr_word(in.dst.value);
            in.dst.kind == OperandKind::VGPR && written_half(in) >= 0 && vgpr != kUnknownWord)
            for (int half = 0; half < 2; ++half) program_.words.mention(vgpr_half(vgpr, half));
        const int lane = constant_lane(in, options_.wave_size);
        if (lane >= 0 && in.opcode == 0x360 && in.src[0].kind == OperandKind::VGPR)
            program_.words.mention(lane_slot(in.src[0].value, lane));
        if (!options_.addtid_slots.empty() && is_addtid(in) && in.opcode == 0xb1 &&
            options_.addtid_slots[i] != kUnknownWord)
            program_.words.mention(options_.addtid_slots[i]);
    }
    mention_spilled_halves(ins);
}

// A slot has halves when a VGPR that has them is spilled to it, and so has the VGPR it is read into.
void StepBuilder::mention_spilled_halves(std::span<const Rdna2Inst> ins) {
    if (options_.addtid_slots.empty()) return;
    StateWords& words = program_.words;
    const auto give_halves = [&](WordId to, WordId from) {
        if (from == kNoWord || to == kNoWord || !words.has_slot(from) || words.has_slot(to))
            return false;
        words.mention(to);
        return true;
    };
    for (bool again = true; again;) {
        again = false;
        for (size_t i = 0; i < ins.size(); ++i) {
            const WordId slot = options_.addtid_slots[i];
            if (!is_addtid(ins[i]) || slot == kUnknownWord || !words.has_slot(slot)) continue;
            const bool load = ins[i].opcode == 0xb1;
            const Operand& moved = load ? ins[i].dst : ins[i].src[1];
            const WordId vgpr = vgpr_word(moved.value);
            if (moved.kind != OperandKind::VGPR || vgpr == kUnknownWord) continue;
            for (int half = 0; half < 2; ++half) {
                const WordId in_slot = addtid_half(slot, half), in_vgpr = vgpr_half(vgpr, half);
                again |= load ? give_halves(in_vgpr, in_slot) : give_halves(in_slot, in_vgpr);
            }
        }
    }
}

// CONFIDENCE: HIGH -- v_writelane_b32 ignores EXEC and replaces one lane.
void StepBuilder::write_lane(const Rdna2Inst& in, const Rdna2InstructionEffects& row) {
    const Operand& source = in.src[0];
    const bool register_source =
        (source.kind == OperandKind::SGPR || source.kind == OperandKind::Special) &&
        scalar_word(source.value) != kUnknownWord && source.value != kNullWord;
    // First, for WriteRule::Copy. The VGPR's own reading of the source, as data, follows.
    if (register_source) read({.word = scalar_word(source.value), .any_domain = true});
    vector_sources(in, row);
    if (in.dst.kind != OperandKind::VGPR) return unknown();
    const WordId vgpr = vgpr_word(in.dst.value);
    const WriteRule rest = options_.lane_write_drops_vgpr ? WriteRule::Forget : WriteRule::MayWrite;
    write({.word = vgpr, .rule = rest});
    write_halves(vgpr, vgpr, rest, false);
    const int lane = constant_lane(in, options_.wave_size);
    if (lane < 0) return write_lane_slots(vgpr, vgpr, WriteRule::MayWrite, false);
    for (WordId slot : program_.words.slots())   // only a slot somebody reads is a word
        if (slot == lane_slot(in.dst.value, lane))
            write({.word = slot, .rule = register_source ? WriteRule::Copy : WriteRule::Assign});
}

// CONFIDENCE: HIGH -- v_readlane_b32 of a constant lane reads that lane, whatever EXEC is.
void StepBuilder::read_lane_slot(const Rdna2Inst& in, int lane) {
    if (in.src[0].kind != OperandKind::VGPR || in.has_modifier) return unknown();
    read({.word = lane_slot(in.src[0].value, lane),
          .any_domain = true,
          .whole = vgpr_word(in.src[0].value)});
    write_scalar(in.dst.value, 1, {.rule = WriteRule::Copy});
}

// CONFIDENCE: MED -- whether EXEC enables a slot's lane is not known, so a write keeps what the
// slot knew unless EXEC enables every lane of the region. A wave launched with fewer lanes than
// its size has no value to read there, as for every cross-lane read (WordRead::every_lane).
void StepBuilder::write_lane_slots(WordId first, WordId last, WriteRule rule, bool loaded) {
    for (WordId slot : program_.words.slots())
        if (is_lane_slot(slot) && slot_vgpr(slot) >= first && slot_vgpr(slot) <= last)
            write({.word = slot,
                   // A scalar written to a lane chosen at run time does not ask EXEC.
                   .rule = rule == WriteRule::MayWrite       ? rule
                           : rule == WriteRule::LaneComplete ? WriteRule::SlotLane
                                                             : WriteRule::SlotLanePartial,
                   .loaded = loaded});
}

void StepBuilder::forget_addtid_slots() {
    for (WordId slot : program_.words.slots())
        if (is_addtid_slot(slot) || is_addtid_half(slot))
            write({.word = slot, .rule = WriteRule::Forget});
}

// CONFIDENCE: HIGH -- slots nearer than one dword per lane overlap, one's lane on another's.
void StepBuilder::addtid_spill(const Rdna2Inst& in) {
    const WordId slot = options_.addtid_slots[program_.steps.size() - 1];
    read_exec();
    read_defined(kM0Word, 1);
    if (in.opcode == 0xb1) {
        read_word(slot);
        const WordId vgpr = vgpr_word(in.dst.value);
        if (vgpr == kUnknownWord) return;
        write({.word = vgpr, .rule = WriteRule::LaneComplete});
        move_halves(vgpr_half(vgpr, 0), slot == kUnknownWord ? kNoWord : addtid_half(slot, 0));
        return write_lane_slots(vgpr, vgpr, WriteRule::LaneComplete, false);
    }
    if (slot == kUnknownWord) return forget_addtid_slots();
    const WordId vgpr =
        in.src[1].kind == OperandKind::VGPR ? vgpr_word(in.src[1].value) : kUnknownWord;
    read_word(vgpr);
    for (WordId word : program_.words.slots()) {
        if (!is_addtid_slot(word) && !is_addtid_half(word)) continue;
        const WordId other = is_addtid_half(word) ? half_addtid(word) : word;
        if (word == slot)
            write({.word = slot, .rule = WriteRule::LaneComplete});
        else if (other != slot &&
                 std::abs(int{other} - int{slot}) < static_cast<int>(options_.wave_size))
            write({.word = word, .rule = WriteRule::Forget});
    }
    move_halves(addtid_half(slot, 0), vgpr == kUnknownWord ? kNoWord : vgpr_half(vgpr, 0));
}

// The two halves of the dword the step moves, `to` and `from` being the low ones. A `from` nobody
// follows is as good as the whole dword.
void StepBuilder::move_halves(WordId to, WordId from) {
    for (int half = 0; to != kNoWord && half < 2; ++half) {
        const auto word = static_cast<WordId>(to + half);
        if (!program_.words.has_slot(word)) continue;
        const bool apart = from != kNoWord && program_.words.has_slot(from);
        write({.word = word,
               .rule = WriteRule::LaneComplete,
               .half_of_last = apart ? static_cast<WordId>(from + half) : kNoWord});
    }
}

}   // namespace prosper::gpu::ir::analysis
