// value_uses.cpp -- see value_uses.hpp.
#include "gpu/recompiler/ir/analysis/value_uses.hpp"

#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <algorithm>
#include <utility>

namespace prosper::gpu::ir::analysis {

namespace {

void add_range(ScalarWords& words, int first, int count) {
    for (int word = std::max(first, 0); word < first + count && word <= kSccWord; ++word)
        words.set(static_cast<size_t>(word));
}

bool memory_format(const Rdna2Inst& in) {
    switch (in.fmt) {
        case Rdna2Format::DS:
        case Rdna2Format::MUBUF:
        case Rdna2Format::MTBUF:
        case Rdna2Format::MIMG:
        case Rdna2Format::FLAT:
        case Rdna2Format::EXP: return true;
        default: return false;
    }
}

// The operand that names a descriptor or a base pointer.
bool resource_operand(const Rdna2Inst& in, uint32_t k) {
    switch (in.fmt) {
        case Rdna2Format::SMEM: return k == 0;
        case Rdna2Format::MUBUF:
        case Rdna2Format::MTBUF:
        case Rdna2Format::FLAT: return k == 1;
        case Rdna2Format::MIMG: return k == 1 || k == 2;
        default: return false;
    }
}

// How many words that operand names: a pointer 2, a V# or S# 4, a T# up to 8.
int resource_words(const Rdna2Inst& in, uint32_t k) {
    if (in.fmt == Rdna2Format::FLAT || (in.fmt == Rdna2Format::SMEM && in.opcode < 8)) return 2;
    return in.fmt == Rdna2Format::MIMG && k == 1 ? 8 : 4;
}

// What an instruction reads when its step does not say: a store, an export, or an instruction
// without a described row. An unknown operand width counts as two words.
void add_undescribed(const Rdna2Inst& in, ScalarWords& values) {
    // CONFIDENCE: HIGH -- no image, buffer or export instruction takes data from M0.
    if (!memory_format(in) || in.fmt == Rdna2Format::DS) values.set(kM0Word);
    add_range(values, kExecWord, 2);
    const int width = memory_format(in) || in.fmt == Rdna2Format::SMEM ? 1 : 2;
    for (uint32_t k = 0; k < in.n_src && k < std::size(in.src); ++k) {
        const Operand& operand = in.src[k];
        const bool scalar =
            operand.kind == OperandKind::SGPR ||
            (operand.kind == OperandKind::Special && operand.value < static_cast<int>(kSccWord));
        if (scalar && operand.value != kNullWord && !resource_operand(in, k))
            add_range(values, operand.value, width);
    }
}

void add_read(const Rdna2Inst& in, const WordRead& read, ScalarWords& values,
              ScalarWords& resources) {
    // CONFIDENCE: HIGH -- the host interpolates, so PRIM_MASK in M0 is not read.
    if (read.word == kM0Word && in.fmt == Rdna2Format::VINTRP) return;
    ScalarWords& words = read.resource ? resources : values;
    for (WordId word : {read.word, read.pair_hi})
        if (word <= kSccWord) words.set(word);
}

// CONFIDENCE: HIGH -- ISA 70648 12.1, 12.3: bitwise operations, a move and a select. SCC, where one
// writes it, depends on both words.
bool works_word_by_word(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::SOP1)
        return in.opcode == kSop1OpcodeMovB64 || in.opcode == kSop1OpcodeNotB64;
    return in.fmt == Rdna2Format::SOP2 &&
           (in.opcode == 0x0b ||   // s_cselect_b64, s_and_b64 .. s_xnor_b64
            (in.opcode >= kSop2OpcodeAndB64 && in.opcode <= 0x1d && in.opcode % 2 != 0));
}

}   // namespace

ScalarWords scalar_reads(const Rdna2Inst& in, const StepProgram& program, const Step& step) {
    ScalarWords words;
    for (const WordRead& read : program.reads_of(step))
        for (WordId word : {read.word, read.pair_hi})
            if (word <= kSccWord) words.set(word);
    if (rdna2_reads_scc_implicitly(in.fmt, in.opcode) != Rdna2Answer::No) words.set(kSccWord);
    // A step names no operands for a store, and the others can leave one out.
    if (memory_format(in) || in.fmt == Rdna2Format::SMEM || step.unknown) {
        if (in.fmt != Rdna2Format::EXP) words.set(kM0Word);
        add_undescribed(in, words);
        for (uint32_t k = 0; k < in.n_src && k < std::size(in.src); ++k)
            if (in.src[k].kind == OperandKind::SGPR || in.src[k].kind == OperandKind::Special)
                add_range(words, in.src[k].value,
                          resource_operand(in, k) ? resource_words(in, k) : 2);
    }
    const Rdna2M0Relative relative = rdna2_instruction_effects(in).m0_relative;
    if (relative != Rdna2M0Relative::None) words.set(kM0Word);
    if (relative != Rdna2M0Relative::None && in.fmt == Rdna2Format::SOP1)
        add_range(words, in.src[0].value, kSgprWords - in.src[0].value);
    return words;
}

ValueUses::Effect ValueUses::effect_of(const Rdna2Inst& in, const StepProgram& program,
                                       const Step& step) {
    Effect effect;
    const Rdna2InstructionEffects& row = rdna2_instruction_effects(in);
    for (const WordRead& read : program.reads_of(step))
        add_read(in, read, effect.values, effect.resources);
    const bool described = !step.unknown && (step.read_count || step.write_count);
    if (step.unknown || (!described && (memory_format(in) || in.fmt == Rdna2Format::SMEM)))
        add_undescribed(in, effect.values);

    const bool relative = row.m0_relative != Rdna2M0Relative::None;
    // s_movrels reads the word M0 selects, from its operand up.
    const bool from_m0 = relative && row.m0_relative != Rdna2M0Relative::Destination;
    if (from_m0 && in.fmt == Rdna2Format::SOP1 && in.src[0].kind == OperandKind::SGPR)
        add_range(effect.values, in.src[0].value, kSgprWords - in.src[0].value);

    bool whole = true;
    for (const WordWrite& write : program.writes_of(step)) {
        if (write.word > kSccWord) {
            whole = false;
            continue;
        }
        effect.results.set(write.word);
        if (write.rule == WriteRule::MayWrite)
            whole = false;
        else
            effect.kills.set(write.word);
    }
    const bool scalar_alu = in.fmt == Rdna2Format::SOP1 || in.fmt == Rdna2Format::SOP2 ||
                            in.fmt == Rdna2Format::SOPK || in.fmt == Rdna2Format::SOPC;
    effect.passes_on = scalar_alu && described && whole && !relative && effect.results.any() &&
                       row.control == Rdna2ControlFlow::None;
    if (effect.passes_on && works_word_by_word(in) && in.dst.value >= 0 &&
        in.dst.value + 1 < static_cast<int>(kSccWord)) {
        effect.half_result = static_cast<WordId>(in.dst.value);
        for (uint32_t k = 0; k < in.n_src && k < std::size(in.src); ++k)
            if (in.src[k].kind == OperandKind::SGPR || in.src[k].kind == OperandKind::Special)
                for (int half = 0; half < 2; ++half)
                    add_range(effect.halves[half], in.src[k].value + half, 1);
    }
    return effect;
}

ScalarWords ValueUses::needed(const Effect& effect, const ScalarWords& after) {
    if (effect.half_result == kNoWord || (effect.results.test(kSccWord) && after.test(kSccWord)))
        return effect.values;
    ScalarWords words = effect.values & ~(effect.halves[0] | effect.halves[1]);   // SCC
    for (size_t half = 0; half < 2; ++half)
        if (after.test(effect.half_result + half)) words |= effect.halves[half] & effect.values;
    return words;
}

ValueUses::ValueUses(std::span<const Rdna2Inst> ins, const StepOptions& options, Use kind) {
    if (ins.empty()) return;
    const StepProgram program = build_steps(ins, options);
    effects_.reserve(ins.size());
    for (size_t i = 0; i < ins.size(); ++i)
        effects_.push_back(effect_of(ins[i], program, program.steps[i]));
    if (kind != Use::Value)
        for (size_t i = 0; i < ins.size(); ++i) {
            effects_[i].values |= std::exchange(effects_[i].resources, {});
            // The step of a store names no descriptor.
            for (uint32_t k = 0; k < ins[i].n_src && k < std::size(ins[i].src); ++k)
                if (resource_operand(ins[i], k) && (ins[i].src[k].kind == OperandKind::SGPR ||
                                                    ins[i].src[k].kind == OperandKind::Special))
                    add_range(effects_[i].values, ins[i].src[k].value, resource_words(ins[i], k));
        }
    if (kind == Use::AnyRead)
        for (Effect& effect : effects_) effect.passes_on = false;
    after_.resize(ins.size());
    solve(ins);
}

void ValueUses::solve(std::span<const Rdna2Inst> ins) {
    const cfg::GuestCfg cfg = cfg::build_guest_cfg(ins, {});
    std::vector<ScalarWords> live(cfg.blocks.size());
    const auto live_out = [&](const cfg::GuestBlock& block) {
        ScalarWords out;
        for (uint32_t next : block.succ)
            if (next != cfg::kNone) out |= live[next];
        // s_setpc can go anywhere. A branch past the end of `ins` leaves the program: the emitter
        // ends the module there and has no code for what stands behind, such as a discard's own
        // s_endpgm. One into the middle of an instruction shows nothing.
        const bool inside = block.taken_pc != cfg::kNone && block.succ[1] == cfg::kNone &&
                            block.taken_pc <= ins.back().pc;
        return block.term == cfg::Terminator::IndirectUnknown || inside ? out.set() : out;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t at = static_cast<uint32_t>(cfg.blocks.size()); at-- > 0;) {
            const cfg::GuestBlock& block = cfg.blocks[at];
            ScalarWords words = live_out(block);
            for (uint32_t i = block.last + 1; i-- > block.first;) {
                after_[i] = words;
                words = live_before(i);
            }
            changed |= words != live[at];
            live[at] = words;
        }
    }
    entry_ = live.front();
}

ScalarWords ValueUses::live_before(uint32_t inst) const {
    const Effect& effect = effects_[inst];
    const ScalarWords words = after_[inst] & ~effect.kills;
    return used(effect, after_[inst]) ? words | needed(effect, after_[inst]) : words;
}

bool ValueUses::reads_value(uint32_t inst, WordId word) const {
    if (inst >= effects_.size() || word > kSccWord) return true;
    const Effect& effect = effects_[inst];
    if (!used(effect, after_[inst])) return false;
    return needed(effect, after_[inst]).test(word) ||
           (!effect.values.test(word) && !effect.resources.test(word));
}

bool ValueUses::has_effect(uint32_t inst) const {
    return inst >= effects_.size() || used(effects_[inst], after_[inst]);
}

}   // namespace prosper::gpu::ir::analysis
