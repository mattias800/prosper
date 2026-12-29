// word_facts.cpp -- the solver. See word_facts.hpp.
#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include "gpu/recompiler/ir/analysis/scanned_masks.hpp"
#include "gpu/recompiler/ir/analysis/spill_slots.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <utility>

namespace prosper::gpu::ir::analysis {

using cfg::GuestBlock;
using cfg::Terminator;

namespace {

bool taken_with_exec_empty(const GuestBlock& from, uint32_t to) {
    if (from.succ[0] == from.succ[1]) return false;
    return (from.term == Terminator::CondExecz && from.succ[1] == to) ||
           (from.term == Terminator::CondExecnz && from.succ[0] == to);
}

bool taken_with_vcc_zero(const GuestBlock& from, uint32_t to) {
    if (from.succ[0] == from.succ[1]) return false;
    return (from.term == Terminator::CondVccz && from.succ[1] == to) ||
           (from.term == Terminator::CondVccnz && from.succ[0] == to);
}

// The branch on VCC being zero, where EXEC has just been ANDed with that VCC.
// CONFIDENCE: HIGH -- ISA 70648 4.3: VCCZ is "VCC == 0".
bool vccz_says_exec_empty(const GuestBlock& from, uint32_t block, uint32_t to,
                          std::span<const Rdna2Inst> ins, const cfg::ExecValues& values,
                          uint32_t wave_size) {
    if (block >= values.vcc_out.size() || !taken_with_vcc_zero(from, to)) return false;
    const uint32_t zero = values.vcc_out[block], exec = values.exec_after[from.last];
    if (zero == cfg::kNone || exec == cfg::kNone) return false;
    const cfg::ExecValue& made = values.values[values.representative(exec)];
    if (made.kind != cfg::ExecValue::Kind::Write || made.inst >= ins.size()) return false;
    const Rdna2Inst& in = ins[made.inst];
    if (in.fmt != Rdna2Format::SOP2 || in.opcode != kSop2OpcodeAndB64 - (wave_size == 32 ? 1u : 0u))
        return false;
    const auto is_zero = [&](uint32_t mask) {
        return mask != cfg::kNone && values.representative(mask) == values.representative(zero);
    };
    return is_zero(values.operands[made.inst].left) || is_zero(values.operands[made.inst].right);
}

// Whether `in` is a logical operation on whole lane masks of the wave: SCC = (result != 0), and the
// result is D, or EXEC for the forms that name it.
bool scc_is_mask_nonzero(const Rdna2Inst& in, uint32_t wave_size) {
    const bool wide = wave_size == 64;
    if (in.fmt == Rdna2Format::SOP2)   // s_and_b32 .. s_xnor_b64: the B64 forms are odd
        return in.opcode >= kSop2OpcodeAndB64 - 1 && in.opcode <= 0x1d &&
               (in.opcode % 2 != 0) == wide;
    if (in.fmt != Rdna2Format::SOP1) return false;
    if (in.opcode == (wide ? 0x08u : 0x07u)) return true;   // s_not
    // The S_*_SAVEEXEC and S_*_WREXEC forms.
    return wide ? (in.opcode >= 0x24 && in.opcode <= 0x2b) ||
                      (in.opcode >= 0x37 && in.opcode <= 0x3a)
                : in.opcode >= 0x3c && in.opcode <= 0x47;
}

// The branch on SCC being zero, where SCC still says whether the mask that is now EXEC has a lane:
// `s_andn2_b64 left, left, exec; s_mov_b64 exec, left; s_cbranch_scc1 again` ends a waterfall.
// CONFIDENCE: HIGH -- ISA 70648 5.7: these operations set SCC if the result is non-zero.
bool scc_says_exec_empty(const cfg::GuestCfg& cfg, uint32_t block, uint32_t to,
                         std::span<const Rdna2Inst> ins, const cfg::ExecValues& values,
                         uint32_t wave_size) {
    const GuestBlock& from = cfg.blocks[block];
    if (from.succ[0] == from.succ[1] ||
        !((from.term == Terminator::CondScc0 && from.succ[1] == to) ||
          (from.term == Terminator::CondScc1 && from.succ[0] == to)))
        return false;
    const uint32_t exec = values.exec_after[from.last];
    if (exec == cfg::kNone) return false;
    const auto is_exec = [&](uint32_t mask) {
        return mask != cfg::kNone && values.representative(mask) == values.representative(exec);
    };
    const uint32_t made = last_scc_writer(cfg, ins, block, from.last + 1);
    if (made == cfg::kNone || !scc_is_mask_nonzero(ins[made], wave_size)) return false;
    if (rdna2_instruction_effects(ins[made]).exec != Rdna2ExecEffect::None)
        return is_exec(values.exec_after[made]);
    return std::ranges::any_of(values.defined[made],
                               [&](const auto& mask) { return is_exec(mask.second); });
}

// v_readlane_b32 of the first or last lane of an EXEC that the current one is within: like
// v_readfirstlane_b32 it reads one of those lanes, whenever one is on. Or of a saved mask that has
// a lane, whatever EXEC is.
void read_lanes_of_exec(StepProgram& program, const cfg::GuestCfg& cfg,
                        std::span<const Rdna2Inst> ins, const cfg::ExecValues& values,
                        const LaneSets& lanes, uint32_t wave_size) {
    for (uint32_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        if (in.fmt != Rdna2Format::VOP3 || in.opcode != 0x360 ||
            in.src[0].kind != OperandKind::VGPR)
            continue;
        const uint32_t saved = scanned_mask_operand(cfg, ins, values, i, wave_size);
        const bool has_lane = saved != cfg::kNone && lanes.of(saved) != kNoLanes;
        const uint32_t scanned =
            has_lane ? saved : exec_lane_operand(cfg, ins, values, i, wave_size);
        if (scanned == cfg::kNone) continue;
        const LaneSet of = lanes.of(scanned);
        if (of == kNoLanes) continue;
        if (!has_lane && !lanes.within(lanes.of(values.exec_before[i]), of)) continue;
        const Step& step = program.steps[i];
        for (WordRead& read : std::span(program.reads).subspan(step.first_read, step.read_count))
            if (read.word == vgpr_word(in.src[0].value)) read.every_lane = false;
        for (WordWrite& write :
             std::span(program.writes).subspan(step.first_write, step.write_count))
            if (write.rule == WriteRule::Assign) {
                write.rule = WriteRule::ScannedLane;
                write.scanned = of;
                write.scanned_has_lane = has_lane;
            }
    }
}

// v_cndmask_b32 takes SRC1 in the lanes of its condition and SRC0 in the others.
void narrow_selected_reads(StepProgram& program, std::span<const Rdna2Inst> ins,
                           const cfg::ExecValues& values, const LaneSets& lanes) {
    for (size_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        const bool select = (in.fmt == Rdna2Format::VOP2 && in.opcode == 0x01) ||
                            (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x101);
        if (!select || in.src[1].kind != OperandKind::VGPR ||
            (in.src[0].kind == OperandKind::VGPR && in.src[0].value == in.src[1].value) ||
            values.operands[i].left == cfg::kNone)
            continue;
        const Step& step = program.steps[i];
        for (WordRead& read : std::span(program.reads).subspan(step.first_read, step.read_count))
            if (read.word == vgpr_word(in.src[1].value)) {
                const LaneSet taken = lanes.of(values.operands[i].left);
                read.taken_in = taken == kNoLanes ? kAllLanes : taken;
            }
    }
}

}   // namespace

WordFacts::WordFacts(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                     const cfg::ExecValues& values, const EntryFact& entry,
                     const WordFactOptions& options)
    : cfg_(cfg), values_(values), options_(options),
      lanes_(cfg, ins, values,
             {options.wave_size, options.entry_exec_full, !options.ablations.full_exec_owner_lost,
              !options.ablations.inverted_exec_unknown, !options.ablations.lane_flags_unread,
              options.lanes_from_zero, options.v0_at_entry}),
      addtid_slots_(options.addtid_is_spill_slot ? addtid_slots(cfg, ins) : std::vector<WordId>{}),
      program_(build_steps(ins, {options.wave_size, options.native_interpolation,
                                 options.guest_words, options.followed_slots,
                                 options.ablations.unruled_results, options.ablations.whole_vgprs,
                                 options.ablations.as_good_as_exec, options.lane_write_drops_vgpr,
                                 options.vcc_dwords_need_proof, options_.bool_vcc_halves,
                                 options_.own_lane_readfirsts, options_.never_empty_readfirsts,
                                 addtid_slots_, &options_.relative_indices, options.allocated_vgprs,
                                 options_.chosen_buffer_reads})),
      entry_fact_([entry, options, lanes = lanes_.of(0)](WordId word) {
          // CONFIDENCE: HIGH -- a region is entered with an EXEC, and the lane sets are stated
          // relative to it. Wave32 ignores the upper half (ISA 70648 2.1).
          if (word == kExecWord || word == kExecWord + 1) {
              WordFact exec = uniform_fact(Validity::Defined);
              if (options.wave_size == 32 || options.guest_words) return exec;
              exec.domain = word == kExecWord ? Domain::MaskLo : Domain::MaskHi;
              exec.mask = kEntryMask;
              return exec;
          }
          // A set of lanes says nothing about one constant lane.
          if (is_lane_slot(word)) {
              if (options.entry_slots.contains(word)) return uniform_fact(Validity::Defined);
              WordFact fact = entry(slot_vgpr(word));
              if (fact.defined_in != kAllLanes) fact.defined_in = kNoLanes;
              if (fact.no_hard_in != kAllLanes) fact.no_hard_in = kNoLanes;
              return fact;
          }
          if (is_vgpr_half(word)) word = half_vgpr(word);
          if (is_addtid_half(word)) word = half_addtid(word);
          if (is_addtid_slot(word) && options.addtid_slots_unspilled)
              return uniform_fact(Validity::Arbitrary);
          // Nothing has been spilled yet, and what LDS held before is not known.
          WordFact fact = word >= kUnknownWord ? WordFact{} : entry(word);
          if (fact.defined_in == kEntryLanes) fact.defined_in = lanes;
          if (fact.no_hard_in == kEntryLanes) fact.no_hard_in = lanes;
          if (options.guest_words) {
              fact.domain = Domain::Data;
              fact.mask = kNoMask;
          }
          if (options.wave_size == 32 || options.guest_words) return fact;
          if (holds_dword(fact.domain)) {
              if (word == kVccWord || word == kVccWord + 1) fact.domain = Domain::DataAndBool;
          } else if (fact.mask == kNoMask) {
              fact.mask = kEntryMasks + word - (fact.domain == Domain::MaskHi ? 1u : 0u);
          }
          return fact;
      }) {
    narrow_selected_reads(program_, ins, values, lanes_);
    read_lanes_of_exec(program_, cfg, ins, values, lanes_, options.wave_size);
    launch_.reserve(program_.words.size());
    for (size_t i = 0; i < program_.words.size(); ++i)
        launch_.push_back(entry_fact_(program_.words.word(i)));
    if (options_.ablations.loop_written_hard) find_loop_writes();
    find_rewritten();
    find_edges(ins);
    solve(ins);
}

// IncomingEdge::exec_empty and JoinTarget::masks, which no round of the solver changes.
void WordFacts::find_edges(std::span<const Rdna2Inst> ins) {
    for (uint32_t from = 0; from < cfg_.blocks.size(); ++from) {
        const GuestBlock& block = cfg_.blocks[from];
        if (options_.ablations.no_exec_empty_edges || !cfg_.reachable[from]) continue;
        // CONFIDENCE: HIGH -- every wave has a lane 0; one with fewer lanes can lack the others.
        const bool lane_on = lanes_.holds_lane(lanes_.of(values_.exec_after[block.last]), 0);
        for (uint32_t to : block.succ)
            if (to != cfg::kNone && lane_on && taken_with_exec_empty(block, to))
                never_taken_.emplace_back(from, to);
            else if (to != cfg::kNone &&
                     (taken_with_exec_empty(block, to) ||
                      vccz_says_exec_empty(block, from, to, ins, values_, options_.wave_size) ||
                      scc_says_exec_empty(cfg_, from, to, ins, values_, options_.wave_size)))
                exec_empty_edges_.emplace_back(from, to);
    }
    std::ranges::sort(exec_empty_edges_);
    std::ranges::sort(never_taken_);
    for (const cfg::ExecValues::MaskPhi& phi : values_.mask_phis) {
        JoinTarget::MaskPhi mask{lanes_.of(phi.value), {}};
        for (const auto& [from, value] : phi.incoming)
            mask.incoming.emplace(from, value == cfg::kNone ? kNoLanes : lanes_.of(value));
        if (mask.value != kNoLanes) mask_phis_[phi.block].push_back(std::move(mask));
    }
}

// A hint only: join_lanes_that_left still asks every back edge whether the word is good there.
void WordFacts::find_rewritten() {
    for (uint32_t header = 0; header < cfg_.blocks.size(); ++header) {
        const auto left = lanes_.left_loops(header);
        if (left.empty()) continue;
        const LaneSet exec = exec_before(cfg_.blocks[header].first);
        std::vector<bool>& words = rewritten_[header];
        words.assign(program_.words.size(), false);
        for (uint32_t block = header; block < cfg_.blocks.size(); ++block) {
            const bool every_pass =
                std::all_of(cfg_.back_edges.begin(), cfg_.back_edges.end(), [&](const auto& edge) {
                    return edge.second != header || lanes_.dominates(block, edge.first);
                });
            if (!every_pass || !lanes_.dominates(header, block)) continue;
            for (uint32_t i = cfg_.blocks[block].first; i <= cfg_.blocks[block].last; ++i) {
                const bool all_it_has =
                    exec_before(i) == exec ||
                    std::ranges::any_of(lanes_.partitions(exec_before(i)), [&](const auto& split) {
                        return std::ranges::find(left, split.part, &LaneSets::LoopLeft::left) !=
                               left.end();
                    });
                if (!all_it_has) continue;
                for (const WordWrite& write : program_.writes_of(program_.steps[i])) {
                    const uint16_t index = program_.words.index(write.word);
                    if (write.rule == WriteRule::LaneComplete && index != kNoWord)
                        words[index] = true;
                }
            }
        }
    }
}

bool& record_word_losses() {
    static bool record = false;
    return record;
}

// A round-robin worklist in reverse post-order. Unreached predecessors are left out of a join, so
// a loop header starts from its forward edges; every entry fact is then met with its previous
// value. CONFIDENCE: HIGH -- facts only descend and a chain of nested lane sets is finite, so this
// ends; and when it does, each entry lies below the join of all its predecessors' exits, which is
// what makes the facts hold on every path.
void WordFacts::solve(std::span<const Rdna2Inst> ins) {
    const size_t blocks = cfg_.blocks.size();
    entry_.resize(blocks);
    exit_.resize(blocks);
    if (launch_.empty()) return;   // the program names no word
    std::vector<bool> pending(blocks, true);
    std::set<size_t> told;   // the word questions answered with a first loss
    for (bool again = true; again;) {
        again = false;
        for (uint32_t block : cfg_.rpo) {
            if (!pending[block]) continue;
            pending[block] = false;
            FactState state = join(block);
            ablate_entry(block, state);
            if (!entry_[block].empty()) {
                for (size_t i = 0; i < state.size(); ++i) {
                    const uint32_t mask = state[i].mask;   // join_masks has met it already
                    state[i] = lanes_.join(state[i], entry_[block][i]);
                    state[i].mask = mask;
                }
                if (state == entry_[block]) continue;
            }
            if (record_word_losses()) note_losses(block, state);
            entry_[block] = state;
            if (record_word_losses()) note_hard_writes(block, state);
            if (!word_questions().empty()) answer_first_loss(*this, cfg_, ins, block, told);
            run_block(block, cfg_.blocks[block].last + 1, state);
            ++transfers_;
            if (state == exit_[block]) continue;
            exit_[block] = std::move(state);
            for (uint32_t next : cfg_.blocks[block].succ)
                if (next != cfg::kNone) pending[next] = again = true;
        }
    }
}

void WordFacts::note_losses(uint32_t block, const FactState& state) {
    const LaneSet exec = exec_before(cfg_.blocks[block].first);
    const auto had = [&](const FactState& facts, size_t word, LaneSet lanes) {
        return !facts.empty() && lanes_.validity(facts[word], lanes) == Validity::Defined;
    };
    for (size_t i = 0; i < state.size(); ++i) {
        if (had(state, i, exec)) continue;
        bool lost = had(entry_[block], i, exec);
        if (entry_[block].empty())
            for (uint32_t pred : cfg_.preds[block])
                lost |= cfg_.reachable[pred] &&
                        had(exit_[pred], i, lanes_.of(values_.exec_after[cfg_.blocks[pred].last]));
        if (lost) losses_.push_back({block, program_.words.word(i), state[i].defined_in});
    }
}

void WordFacts::note_hard_writes(uint32_t block, FactState state) {
    for (uint32_t inst = cfg_.blocks[block].first; inst <= cfg_.blocks[block].last; ++inst) {
        run_step(inst, state);
        for (const WordWrite& write : program_.writes_of(program_.steps[inst])) {
            if (write.word == kUnknownWord || write.word == kNoWord) continue;
            const WordFact& fact = state[program_.words.index(write.word)];
            const auto known = std::ranges::find_if(losses_, [&](const Loss& loss) {
                return loss.inst == inst && loss.word == write.word;
            });
            if (known == losses_.end() && fact.no_hard_in == kNoLanes)
                losses_.push_back({block, write.word, fact.defined_in, inst});
        }
    }
}

FactState WordFacts::join(uint32_t block) const {
    std::vector<IncomingEdge> edges;
    std::vector<FactState> vcc_zero;   // the exits of predecessors, with what the branch proved
    vcc_zero.reserve(cfg_.preds[block].size());
    if (block == 0) edges.push_back({&launch_, 0, lanes_.of(0)});
    for (uint32_t pred : cfg_.preds[block]) {
        if (!cfg_.reachable[pred] || exit_[pred].empty()) continue;
        if (std::ranges::binary_search(never_taken_, std::pair(pred, block))) continue;
        const GuestBlock& from = cfg_.blocks[pred];
        const FactState* facts = &exit_[pred];
        if (taken_with_vcc_zero(from, block)) {
            // Whatever VCC was made of, here it is zero, in every lane.
            facts = &vcc_zero.emplace_back(*facts);
            const WordId last = options_.wave_size == 32 ? kVccWord : kVccWord + 1;
            for (WordId word = kVccWord; word <= last; ++word)
                if (const auto index = program_.words.index(word); index < facts->size())
                    vcc_zero.back()[index].defined_in = vcc_zero.back()[index].no_hard_in =
                        kAllLanes;
        }
        edges.push_back({facts, pred, lanes_.of(values_.exec_after[from.last]),
                         std::ranges::binary_search(exec_empty_edges_, std::pair(pred, block)),
                         lanes_.dominates(block, pred)});
    }
    const auto rewritten = rewritten_.find(block);
    const auto masks = mask_phis_.find(block);
    const JoinTarget target{block, exec_before(cfg_.blocks[block].first),
                            rewritten == rewritten_.end() ? nullptr : &rewritten->second,
                            masks == mask_phis_.end() ? std::span<const JoinTarget::MaskPhi>{}
                                                      : masks->second};
    FactState state(launch_.size());
    if (edges.empty()) return state;
    for (size_t i = 0; i < state.size(); ++i) state[i] = join_word(lanes_, edges, target, i);
    join_masks(block, edges, state);
    return state;
}

// Names the masks words hold halves of at a block's entry. A name every edge agrees on stays.
// Otherwise the words that hold the same masks, edge by edge, are halves of one phi, named by the
// first of them. A phi of this very block is never what every edge agrees on: on the first way in
// there is none.
//
// Solving revises the names: one that was ever a phi, or that changed, is one from then on, and
// words told apart once stay apart. CONFIDENCE: HIGH -- so each word's name changes finitely often,
// and at the fixpoint two words share a name only if they agree on every edge.
void WordFacts::join_masks(uint32_t block, std::span<const IncomingEdge> edges,
                           FactState& state) const {
    constexpr uint32_t kPhi = 0x80000000u, kIndexBits = 12;
    const FactState& before = entry_[block];
    std::map<std::vector<uint32_t>, uint32_t> phis;
    for (size_t i = 0; i < state.size(); ++i) {
        const uint32_t first = (*edges.front().facts)[i].mask;
        const uint32_t last = before.empty() ? first : before[i].mask;
        bool unknown = last == kUnknownMask, same = last == first;
        for (const IncomingEdge& edge : edges) {
            unknown |= (*edge.facts)[i].mask == kUnknownMask;
            same &= (*edge.facts)[i].mask == first;
        }
        if (same || unknown) {
            state[i].mask = same ? first : kUnknownMask;
            continue;
        }
        std::vector<uint32_t> key{last};
        for (const IncomingEdge& edge : edges) key.push_back((*edge.facts)[i].mask);
        const auto name =
            phis.try_emplace(std::move(key), kPhi | block << kIndexBits | static_cast<uint32_t>(i));
        const bool fits = i < 1u << kIndexBits && block < 1u << (31 - kIndexBits);
        state[i].mask = fits ? name.first->second : kUnknownMask;
    }
}

void WordFacts::run_step(uint32_t inst, FactState& state) const {
    apply_step(program_, program_.steps[inst], lanes_, exec_before(inst), state);
    if (!options_.ablations.one_sided) return;
    for (WordFact& fact : state)
        if (fact.defined_in != kNoLanes) fact.no_hard_in = fact.defined_in;
}

void WordFacts::run_block(uint32_t block, uint32_t end, FactState& state) const {
    for (uint32_t inst = cfg_.blocks[block].first; inst < end; ++inst) run_step(inst, state);
}

void WordFacts::ablate_entry(uint32_t block, FactState& state) const {
    const WordFactAblations& ablate = options_.ablations;
    if (ablate.drop_owners_at_entries)
        for (WordFact& fact : state) {
            if (fact.defined_in != kAllLanes) fact.defined_in = kNoLanes;
            if (fact.no_hard_in != kAllLanes) fact.no_hard_in = kNoLanes;
        }
    if (ablate.full_exec_owner_lost)
        for (WordFact& fact : state) {
            if (lanes_.enables_every_lane(fact.defined_in)) fact.defined_in = kNoLanes;
            if (lanes_.enables_every_lane(fact.no_hard_in)) fact.no_hard_in = kNoLanes;
        }
    if (ablate.loop_written_hard && !loop_writes_[block].empty())
        for (size_t i = 0; i < state.size(); ++i)
            if (loop_writes_[block][i]) state[i].defined_in = state[i].no_hard_in = kNoLanes;
}

// loop_writes_: per loop header, the words its natural loops write.
void WordFacts::find_loop_writes() {
    loop_writes_.resize(cfg_.blocks.size());
    for (const auto& [tail, header] : cfg_.back_edges) {
        std::vector<bool> inside(cfg_.blocks.size());
        std::vector<uint32_t> body{header}, work{tail};
        inside[header] = true;
        while (!work.empty()) {
            const uint32_t block = work.back();
            work.pop_back();
            if (inside[block]) continue;
            inside[block] = true;
            body.push_back(block);
            for (uint32_t pred : cfg_.preds[block])
                if (cfg_.reachable[pred]) work.push_back(pred);
        }
        auto& written = loop_writes_[header];
        written.resize(program_.words.size());
        for (uint32_t block : body)
            for (uint32_t inst = cfg_.blocks[block].first; inst <= cfg_.blocks[block].last; ++inst)
                for (const WordWrite& write : program_.writes_of(program_.steps[inst]))
                    written[program_.words.index(write.word)] = true;
    }
}

const FactState* WordFacts::facts_at_entry(uint32_t block) const {
    return block < entry_.size() && cfg_.reachable[block] ? &entry_[block] : nullptr;
}

FactState WordFacts::facts_at(uint32_t block, uint32_t inst) const {
    FactState state;
    if (const FactState* entry = facts_at_entry(block)) {
        state = *entry;
        run_block(block, inst, state);
    }
    return state;
}

LaneSet WordFacts::exec_before(uint32_t inst) const {
    return inst < values_.exec_before.size() ? lanes_.of(values_.exec_before[inst]) : kNoLanes;
}

WordFact WordFacts::fact(const FactState& state, WordId word) const {
    const uint16_t index = program_.words.index(word);
    if (index == kNoWord) return entry_fact_(word);
    return index < state.size() ? state[index] : WordFact{};
}

Validity WordFacts::validity(uint32_t block, uint32_t inst, WordId word) const {
    return lanes_.validity(fact(facts_at(block, inst), word), exec_before(inst));
}

Validity WordFacts::validity_after(uint32_t block, uint32_t inst, WordId word) const {
    return lanes_.validity(fact(facts_at(block, inst + 1), word), exec_after(inst));
}

std::optional<Validity> WordFacts::read_validity(uint32_t block, uint32_t inst, WordId word) const {
    if (!facts_at_entry(block)) return Validity::Hard;   // unreachable
    const FactState state = facts_at(block, inst);
    SourceFacts sources;
    bool read_it = false;
    for (const WordRead& read : program_.reads_of(program_.steps[inst])) {
        if (read.word != word) continue;
        read_it = true;
        add_source(sources, program_, lanes_, exec_before(inst), state, read);
    }
    // An accumulator, or a write of part of the word, reads the old one in the lanes it writes.
    for (const WordWrite& write : program_.writes_of(program_.steps[inst])) {
        if (write.rule != WriteRule::LanePartial || word < write.word ||
            word > (write.last == kNoWord ? write.word : write.last))
            continue;
        read_it = true;
        add_source(sources, program_, lanes_, exec_before(inst), state, {.word = word});
    }
    if (!read_it) return std::nullopt;
    return validity_as_read({sources.defined_in, sources.no_hard_in, Domain::Data, false}, inst);
}

Validity WordFacts::source_validity(uint32_t block, uint32_t inst) const {
    const FactState state = facts_at(block, inst);
    if (state.empty()) return Validity::Hard;
    SourceFacts sources;
    const auto reads = program_.reads_of(program_.steps[inst]);
    for (size_t i = program_.steps[inst].lanes_first; i < reads.size(); ++i)
        add_source(sources, program_, lanes_, exec_before(inst), state, reads[i]);
    const WordFact fact{sources.defined_in, sources.no_hard_in, Domain::Data, false};
    return validity_as_read(fact, inst);
}

Validity WordFacts::validity_as_read(const WordFact& fact, uint32_t inst) const {
    const Validity all = lanes_.validity(fact, lanes_read(inst));
    const int lane = lanes_.first_lane(exec_before(inst));
    if (all == Validity::Defined || lane < 0) return all;
    for (const WordWrite& write : program_.writes_of(program_.steps[inst])) {
        if (write.rule != WriteRule::FirstLane && write.rule != WriteRule::SureFirstLane) continue;
        if (lanes_.holds_lane(fact.defined_in, lane)) return Validity::Defined;
        if (lanes_.holds_lane(fact.no_hard_in, lane)) return Validity::Arbitrary;
    }
    return all;
}

LaneSet WordFacts::lanes_read(uint32_t inst) const {
    for (const WordWrite& write : program_.writes_of(program_.steps[inst]))
        if (write.rule == WriteRule::ScannedLane) return write.scanned;
    return exec_before(inst);
}

}   // namespace prosper::gpu::ir::analysis
