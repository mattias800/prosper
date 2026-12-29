// guest_validity.cpp -- see guest_validity.hpp.
#include "gpu/recompiler/dispatcher/guest_validity.hpp"

#include "gpu/recompiler/ir/analysis/spill_slots.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/rdna2_active_vector_words.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"

#include <algorithm>
#include <utility>

namespace prosper::gpu::dispatcher {

using namespace ir::analysis;

namespace {

// v_readfirstlane_b32, whether or not it is known to find a lane on.
bool one_lane(WriteRule rule) {
    return rule == WriteRule::FirstLane || rule == WriteRule::SureFirstLane;
}

// The set EXEC enables where a branch on it leads to `block` and to nowhere else because a lane is
// on: some lane is in that set from here on. kNoLanes for any other way in.
LaneSet nonempty_on_entry(const ir::cfg::GuestCfg& cfg, const WordFacts& facts, uint32_t block) {
    const auto& preds = cfg.preds[block];
    if (preds.size() != 1 || !cfg.reachable[preds.front()]) return kNoLanes;
    const ir::cfg::GuestBlock& from = cfg.blocks[preds.front()];
    const bool execz = from.term == ir::cfg::Terminator::CondExecz;
    if (!execz && from.term != ir::cfg::Terminator::CondExecnz) return kNoLanes;
    return from.succ[!execz] == block && from.succ[execz] != block ? facts.exec_before(from.last)
                                                                   : kNoLanes;
}

int register_number(WordId word) {
    return word == kSccWord ? kSccOperand : word;
}

}   // namespace

GuestValidity::GuestValidity(const SpirvCompute& b, const DispatchRequest& request,
                             const RegState& initial, const DispatchPlan& plan)
    : ins_(request.ins), region_(b, request, initial, plan), mask_words_(mask_gives_words(b)) {
    if (!word_questions().empty() || record_word_losses())
        answer_word_questions(*region_.facts, region_.cfg, ins_);
    keep_unnamed(initial, plan.registers);
    before_.resize(ins_.size());
    find_nonempty();
    name_addtid_slots();
    for (uint32_t block : region_.cfg.rpo) replay_block(block);
}

// The code after the region may read a register that the region does not name: its marks pass
// through every block.
void GuestValidity::keep_unnamed(const RegState& initial, const DispatchRegisters& registers) {
    const auto& words = region_.facts->program().words;
    for (const auto& [reg, mark] : initial.vreg_source_marks) {
        if (registers.vregs.contains(reg)) continue;
        if (mark.memory) unnamed_.loaded_vectors.insert(reg);
        if (!mark.placeholder && !mark.hard) continue;
        unnamed_.missing_vectors.insert(reg);
        if (!(mark.placeholder && mark.hard && mark.arbitrary)) unnamed_.hard_vectors.insert(reg);
    }
    const auto unnamed = [&](int reg) { return words.index(scalar_word(reg)) == kNoWord; };
    for (int reg : initial.sreg_merge_placeholder)
        if (unnamed(reg)) unnamed_.missing_scalars.insert(reg);
    for (int reg : initial.sreg_memory_pattern)
        if (unnamed(reg)) unnamed_.loaded_scalars.insert(reg);
}

void GuestValidity::find_nonempty() {
    const auto& cfg = region_.cfg;
    nonempty_.resize(cfg.blocks.size());
    for (uint32_t block : cfg.rpo) {   // a dominator comes before what it dominates
        if (cfg.idom[block] != block) nonempty_[block] = nonempty_[cfg.idom[block]];
        const LaneSet on = nonempty_on_entry(cfg, *region_.facts, block);
        if (on != kNoLanes) nonempty_[block].push_back(on);
    }
}

// The analysis names an ADDTID slot by its address, M0 + offset; the emitter and its variable name it
// by the offset. Two pairs of the same sum are one slot to the analysis and two to the emitter, of
// which one can hold an older word. So the names are only joined where every access has the same M0.
void GuestValidity::name_addtid_slots() {
    if (!region_.options.addtid_is_spill_slot) return;
    const auto slots = addtid_slots(region_.cfg, ins_);
    std::optional<uint32_t> m0;
    for (size_t inst = 0; inst < slots.size(); ++inst) {
        if (!is_addtid(ins_[inst])) continue;
        if (slots[inst] == kUnknownWord) return;
        const uint32_t here = (slots[inst] - kAddtidSlots) * 4u - (ins_[inst].literal & 0xffffu);
        if (m0 && *m0 != here) return;
        m0 = here;
    }
    addtid_m0_ = m0;
}

namespace {
std::pair<int, int> lane_slot(WordId word) {
    return {static_cast<int>((word - kLaneSlots) / 64), static_cast<int>((word - kLaneSlots) % 64)};
}
}   // namespace

int GuestValidity::slot_word(WordId slot) const {
    return addtid_spill_word((slot - kAddtidSlots) * 4u - addtid_m0_.value_or(0));
}

int GuestValidity::vector_number(WordId word) const {
    if (word >= kVgprWords && word < kVgprEnd) return word - kVgprWords;
    return addtid_m0_ && is_addtid_slot(word) ? slot_word(word) : -1;
}

// CONFIDENCE: HIGH -- a scalar fact confined to a set S reads "whenever S is not empty"
// (ir/analysis/AGENTS.md). A scalar instruction, a branch above all, also runs with EXEC empty, so
// the word may be used only for every lane or where a branch proved a lane of S on. That branch
// dominates `block`, so S names the same EXEC in both places.
bool GuestValidity::scalar_defined(const WordFact& fact, uint32_t block) const {
    if (fact.defined_in == kAllLanes) return true;
    return fact.defined_in != kNoLanes && std::ranges::any_of(nonempty_[block], [&](LaneSet on) {
               return region_.facts->lanes().within(on, fact.defined_in);
           });
}

bool GuestValidity::scalar_scoped(const WordFact& fact, uint32_t block, LaneSet exec) const {
    return !scalar_defined(fact, block) && holds_dword(fact.domain) && exec != kNoLanes &&
           region_.facts->lanes().validity(fact, exec) == Validity::Defined;
}

bool GuestValidity::defined(const Rdna2Inst& in, int word) const {
    const auto inst = static_cast<size_t>(&in - ins_.data());
    return inst < before_.size() && word >= 0 && word < 256 &&
           before_[inst].test(static_cast<size_t>(word));
}

void GuestValidity::update_scalars(uint32_t block, const FactState& state, Scalars& known) const {
    const StateWords& words = region_.facts->program().words;
    for (size_t i = 0; i < words.size() && words.word(i) <= kSccWord; ++i)
        known.set(static_cast<size_t>(register_number(words.word(i))),
                  scalar_defined(state[i], block));
}

void GuestValidity::replay_block(uint32_t block) {
    const WordFacts& facts = *region_.facts;
    const FactState* entry = facts.facts_at_entry(block);
    if (!entry || entry->empty()) return;
    const StepProgram& program = facts.program();
    FactState state = *entry;
    Scalars known;
    update_scalars(block, state, known);
    const auto& guest = region_.cfg.blocks[block];
    for (uint32_t inst = guest.first; inst <= guest.last; ++inst) {
        before_[inst] = known;
        const Step& step = program.steps[inst];
        const LaneSet before = facts.exec_before(inst), after = facts.exec_after(inst);
        for (const WordRead& read : program.reads_of(step))
            if (addtid_m0_ && is_addtid_slot(read.word)) {
                const Validity slot =
                    facts.lanes().validity(state[program.words.index(read.word)], before);
                if (slot == Validity::Defined) addtid_reloads_.insert(ins_[inst].pc);
                if (slot == Validity::Arbitrary) arbitrary_addtid_reloads_.insert(ins_[inst].pc);
            }
        apply_step(program, step, facts.lanes(), before, state);
        bool scalars = step.unknown;
        std::set<int> genuine;
        const auto consider = [&](size_t index) {
            const int number = vector_number(program.words.word(index));
            if (number >= 0 && facts.lanes().validity(state[index], after) == Validity::Defined)
                genuine.insert(number);
        };
        for (const WordWrite& write : program.writes_of(step)) {
            scalars |= write.word <= kSccWord;
            if (write.word <= kVccWord + 1 || is_lane_slot(write.word)) {
                const WordFact& fact = state[program.words.index(write.word)];
                if (holds_dword(fact.domain) &&
                    facts.lanes().validity(fact, kAllLanes) == Validity::Arbitrary) {
                    auto& written = arbitrary_after_[ins_[inst].pc];
                    if (is_lane_slot(write.word))
                        written.slots.insert(lane_slot(write.word));
                    else
                        written.scalars.insert(register_number(write.word));
                }
            }
            if (before == after && write.word <= kVccWord + 1) {
                const WordFact& fact = state[program.words.index(write.word)];
                if (scalar_scoped(fact, block, after))
                    exec_scalars_after_[ins_[inst].pc].insert(register_number(write.word));
                if (one_lane(write.rule) && holds_dword(fact.domain)) {
                    if (scalar_defined(fact, block))
                        first_lanes_defined_.insert(ins_[inst].pc);
                    else if (facts.lanes().validity(fact, kAllLanes) == Validity::Arbitrary)
                        first_lanes_arbitrary_.insert(ins_[inst].pc);
                }
            }
            if (before != after || vector_number(write.word) < 0) continue;
            if (is_addtid_slot(write.word)) {
                consider(program.words.index(write.word));
                continue;
            }
            for (size_t i = program.words.index(write.word); i < program.words.size(); ++i) {
                if (program.words.word(i) >
                    std::min<WordId>(write.last == kNoWord ? write.word : write.last, kVgprEnd - 1))
                    break;
                consider(i);
            }
        }
        if (scalars) update_scalars(block, state, known);
        // Another EXEC: what is genuine in its lanes is another set.
        if (before != after)
            for (size_t i = 0; i < program.words.size(); ++i) consider(i);
        if (!genuine.empty()) exec_vectors_after_[ins_[inst].pc] = std::move(genuine);
    }
}

EntryValidity GuestValidity::entry(uint32_t block, const BlockTags& tags,
                                   const DispatchRegisters& registers) const {
    const WordFacts& facts = *region_.facts;
    const FactState& state = *facts.facts_at_entry(block);
    const LaneSet exec = facts.exec_before(region_.cfg.blocks[block].first);
    EntryValidity result = unnamed_;
    result.exec_full = exec == kAllLanes;
    const auto scalar = [&](int reg) {
        const WordFact fact = facts.fact(state, scalar_word(reg));
        if (!scalar_defined(fact, block)) {
            result.missing_scalars.insert(reg);
            if (tags.scalar_words.contains(reg) && scalar_scoped(fact, block, exec))
                result.exec_scalars.insert(reg);
            if (tags.scalar_words.contains(reg) && holds_dword(fact.domain) &&
                facts.lanes().validity(fact, kAllLanes) == Validity::Arbitrary)
                result.arbitrary_scalars.insert(reg);
        }
        if (fact.loaded) result.loaded_scalars.insert(reg);
    };
    for (int reg : tags.scalar_words) scalar(reg);
    for (int reg : tags.mask_words) scalar(reg);
    for (int base : tags.mask_pairs) {
        scalar(base);
        scalar(base + 1);
    }
    const auto held = [&](int reg) {
        return tags.scalar_words.contains(reg) || tags.mask_words.contains(reg) ||
               tags.mask_pairs.contains(reg) || tags.mask_pairs.contains(reg - 1);
    };
    // Only the ballots of a mask (mask_gives_words) read a VCC word that no path is known to hold.
    const int last = mask_words_ ? 107 : 105;
    for (int reg : registers.sregs)
        if (reg <= last && !held(reg) && scalar_defined(facts.fact(state, scalar_word(reg)), block))
            result.lost_scalars.insert(reg);
    if (tags.scalar_scc && !scalar_defined(facts.fact(state, kSccWord), block))
        result.missing_scalars.insert(kSccOperand);
    for (int reg : registers.vregs) {
        const WordFact fact = facts.fact(state, vgpr_word(reg));
        const Validity everywhere = facts.lanes().validity(fact, kAllLanes);
        if (fact.loaded) result.loaded_vectors.insert(reg);
        if (everywhere == Validity::Defined) continue;
        result.missing_vectors.insert(reg);
        if (everywhere == Validity::Hard) result.hard_vectors.insert(reg);
        if (facts.lanes().validity(fact, exec) == Validity::Defined)
            result.exec_vectors.insert(reg);
    }
    add_slots(state, block, tags, result);
    return result;
}

void GuestValidity::add_slots(const FactState& state, uint32_t block, const BlockTags& tags,
                              EntryValidity& result) const {
    const WordFacts& facts = *region_.facts;
    const LaneSet exec = facts.exec_before(region_.cfg.blocks[block].first);
    const StateWords& words = facts.program().words;
    for (size_t i = 0; i < words.size(); ++i) {
        const WordId word = words.word(i);
        if (addtid_m0_ && is_addtid_slot(word)) {
            if (facts.lanes().validity(state[i], exec) == Validity::Defined)
                result.exec_vectors.insert(slot_word(word));
            if (facts.lanes().validity(state[i], kAllLanes) == Validity::Defined)
                result.full_addtid_slots.insert(slot_word(word));
        }
        if (!is_lane_slot(word)) continue;
        const std::pair slot = lane_slot(word);
        const auto tag = tags.slot_domains.find(slot);
        const bool typed = tag != tags.slot_domains.end() && tag->second != SpillSlotDomain::Other;
        if ((!typed || tag->second != SpillSlotDomain::Conflict) &&
            scalar_defined(state[i], block)) {
            result.defined_slots.insert(slot);
            if (!typed) result.untyped_slots.insert(slot);
        } else if ((!typed || tag->second == SpillSlotDomain::Data) &&
                   holds_dword(state[i].domain) &&
                   facts.lanes().validity(state[i], kAllLanes) == Validity::Arbitrary) {
            result.arbitrary_slots.insert(slot);
        }
        // A slot typed as a mask holds a predicate of this wave, even one computed from loaded words.
        if (state[i].loaded && !(typed && is_mask_domain(tag->second)))
            result.loaded_slots.insert(slot);
    }
}

void GuestValidity::publish(DispatchPlan& plan) const {
    auto& validity = plan.validity;
    validity.exec_vectors_after = exec_vectors_after_;
    validity.exec_scalars_after = exec_scalars_after_;
    validity.arbitrary_after = arbitrary_after_;
    validity.at_pc.first_lane_defined = first_lanes_defined_;
    validity.at_pc.first_lane_arbitrary = first_lanes_arbitrary_;
    validity.at_pc.addtid_reload = addtid_reloads_;
    validity.at_pc.addtid_reload_arbitrary = arbitrary_addtid_reloads_;
    validity.at_pc.relative_indices = region_.options.relative_indices;
    validity.addtid_m0 = addtid_m0_;
    for (uint32_t block = 0; block < validity.in.size(); ++block) {
        const BlockTags* tags = plan.tags.at(block);
        if (tags && region_.facts->facts_at_entry(block))
            validity.in[block] = entry(block, *tags, plan.registers);
    }
}

}   // namespace prosper::gpu::dispatcher
