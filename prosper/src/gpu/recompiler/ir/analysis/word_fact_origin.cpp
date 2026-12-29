// word_fact_origin.cpp -- see word_fact_origin.hpp.
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"

#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string_view>
#include <tuple>

namespace prosper::gpu::ir::analysis {

namespace {
std::string lane_set(LaneSet set) {
    return set == kNoLanes ? "none" : set == kAllLanes ? "all" : "e" + std::to_string(set);
}

class OriginWalk {
public:
    OriginWalk(const WordFacts& facts, const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
               Validity wanted)
        : facts_(facts), cfg_(cfg), ins_(ins), wanted_(wanted) {}

    std::string run(uint32_t inst, bool after, WordId word) {
        if (word == kNoWord && !bad_read(inst, 1, word)) return finish("sources of", inst, word);
        exec_ = whole_ ? kAllLanes : facts_.exec_before(inst);
        if (after) {
            exec_ = facts_.exec_after(inst);
            at_end_of_ = block_of(cfg_, inst++);
        }
        while (path_.size() < 64) {
            const uint32_t block = at_end_of_ != cfg::kNone ? at_end_of_ : block_of(cfg_, inst);
            if (!visited_.emplace(inst, at_end_of_, word).second) return finish("loop", inst, word);
            const uint32_t writer = last_write(block, inst, word);
            if (writer == cfg::kNone) {
                if (block == 0 && above(facts_.facts_at_entry(0), word))
                    return "launch " + word_name(word) + trail();
                const uint32_t pred = bad_predecessor(block, word);
                if (pred == cfg::kNone) return finish("join", cfg_.blocks[block].first, word);
                inst = cfg_.blocks[pred].last + 1;
                path_.push_back(ins_[inst - 1].pc);
                at_end_of_ = pred;
                continue;
            }
            path_.push_back(ins_[writer].pc);
            at_end_of_ = cfg::kNone;
            WordId next = word;
            if (!bad_read(writer, 0, next)) {
                if (!keeps_old(writer, word)) return finish("write", writer, word);
                inst = writer;
                continue;
            }
            if (next == kUnknownWord) return finish("row", writer, word);
            inst = writer;
            word = next;
            exec_ = whole_ ? kAllLanes : facts_.exec_before(writer);
        }
        return finish("far", inst, word);
    }

private:
    bool above(const FactState* state, WordId word) const {
        return state && facts_.lanes().validity(facts_.fact(*state, word), exec_) > wanted_;
    }

    // The first read of `inst` from `first` on that its own lanes find bad.
    bool bad_read(uint32_t inst, uint32_t first, WordId& word) {
        const StepProgram& program = facts_.program();
        const auto reads = program.reads_of(program.steps[inst]);
        const uint32_t block = block_of(cfg_, inst);
        const FactState state = facts_.facts_at(block, inst);
        const LaneSet exec = facts_.exec_before(inst);
        for (size_t i = first; i < reads.size(); ++i) {
            SourceFacts source;
            add_source(source, program, facts_.lanes(), exec, state, reads[i]);
            const WordFact fact{source.defined_in, source.no_hard_in, Domain::Data, false};
            if (facts_.lanes().validity(fact, exec) <= wanted_) continue;
            word = reads[i].word;
            whole_ = reads[i].every_lane;
            if (reads[i].half != kNoWord && program.words.index(reads[i].half) != kNoWord)
                word = reads[i].half;
            // A pair is as bad as its worse half.
            if (reads[i].pair_hi != kNoWord &&
                facts_.lanes().validity(facts_.fact(state, word), exec) <= wanted_)
                word = reads[i].pair_hi;
            return true;
        }
        return false;
    }

    bool keeps_old(uint32_t inst, WordId word) const {
        const StepProgram& program = facts_.program();
        for (const WordWrite& write : program.writes_of(program.steps[inst]))
            if (write.word == word) return keeps_old_value(write.rule);
        return false;
    }

    uint32_t last_write(uint32_t block, uint32_t inst, WordId word) const {
        const StepProgram& program = facts_.program();
        for (uint32_t i = inst; i-- > cfg_.blocks[block].first;) {
            if (program.steps[i].unknown) return i;
            for (const WordWrite& write : program.writes_of(program.steps[i]))
                if (write.word == word ||
                    (write.last != kNoWord && word >= write.word && word <= write.last))
                    return i;
        }
        return cfg::kNone;
    }

    uint32_t bad_predecessor(uint32_t block, WordId word) const {
        for (uint32_t pred : cfg_.preds[block]) {
            if (!cfg_.reachable[pred]) continue;
            const FactState state = facts_.facts_at(pred, cfg_.blocks[pred].last + 1);
            if (above(&state, word) && !visited_.contains({cfg_.blocks[pred].last + 1, pred, word}))
                return pred;
        }
        return cfg::kNone;
    }

    std::string incoming(uint32_t inst, WordId word) const {
        const uint32_t block = block_of(cfg_, inst);
        std::string text = " exec=" + lane_set(facts_.exec_before(inst));
        for (uint32_t pred : cfg_.preds[block]) {
            if (!cfg_.reachable[pred]) continue;
            const uint32_t last = cfg_.blocks[pred].last;
            const WordFact fact = facts_.fact(facts_.facts_at(pred, last + 1), word);
            text += " " + std::to_string(ins_[last].pc) + ":" + lane_set(fact.defined_in) + "/" +
                    lane_set(fact.no_hard_in);
        }
        return text;
    }

    std::string trail() const {
        std::string text = " [";
        for (size_t i = 0; i < path_.size() && i < 12; ++i)
            text += (i ? " " : "") + std::to_string(path_[i]);
        return text + (path_.size() > 12 ? " ...]" : "]");
    }

    std::string finish(const char* what, uint32_t inst, WordId word) const {
        const Rdna2Inst& in = ins_[std::min<size_t>(inst, ins_.size() - 1)];
        const char* name = rdna2_instruction_effects(in).name;
        std::string text = std::string(what) + " " + std::to_string(in.pc) + " " +
                           (name ? name : "?") + " " + word_name(word);
        if (word != kUnknownWord && word != kNoWord && inst < ins_.size()) {
            const WordFact fact = facts_.fact(facts_.facts_at(block_of(cfg_, inst), inst), word);
            text += " in=" + lane_set(fact.defined_in) + "/" + lane_set(fact.no_hard_in) +
                    " want=" + lane_set(exec_);
            if (std::string_view(what) == "join") text += incoming(inst, word);
        }
        return text + trail();
    }

    const WordFacts& facts_;
    const cfg::GuestCfg& cfg_;
    std::span<const Rdna2Inst> ins_;
    Validity wanted_;
    LaneSet exec_ = kNoLanes;   // the lanes whose value is wanted
    bool whole_ = false;   // the last bad read wants every lane
    uint32_t at_end_of_ = cfg::kNone;
    std::set<std::tuple<uint32_t, uint32_t, WordId>> visited_;   // inst, at_end_of_, word
    std::vector<uint32_t> path_;
};

}   // namespace

uint32_t block_of(const cfg::GuestCfg& cfg, uint32_t inst) {
    const auto after =
        std::upper_bound(cfg.blocks.begin(), cfg.blocks.end(), inst,
                         [](uint32_t i, const cfg::GuestBlock& block) { return i < block.first; });
    return after == cfg.blocks.begin() ? cfg::kNone
                                       : static_cast<uint32_t>(after - cfg.blocks.begin() - 1);
}

std::string word_name(WordId word) {
    if (word == kNoWord) return "sources";
    if (word == kUnknownWord) return "unknown";
    if (is_lane_slot(word))
        return word_name(slot_vgpr(word)) + "[" + std::to_string((word - kLaneSlots) % 64) + "]";
    if (is_vgpr_half(word))
        return word_name(half_vgpr(word)) + ((word - kVgprHalves) % 2 ? ".hi" : ".lo");
    if (is_addtid_half(word))
        return word_name(half_addtid(word)) + ((word - kAddtidHalves) % 2 ? ".hi" : ".lo");
    if (is_addtid_slot(word)) return "lds[" + std::to_string((word - kAddtidSlots) * 4) + "]";
    if (word >= kVgprWords) return "v" + std::to_string(word - kVgprWords);
    if (word == kSccWord) return "scc";
    if (word == kM0Word) return "m0";
    if (word == kExecWord || word == kExecWord + 1) return word == kExecWord ? "exec" : "exec_hi";
    if (word == kVccWord || word == kVccWord + 1) return word == kVccWord ? "vcc" : "vcc_hi";
    return "s" + std::to_string(word);
}

std::string fact_origin(const WordFacts& facts, const cfg::GuestCfg& cfg,
                        std::span<const Rdna2Inst> ins, uint32_t inst, bool after, WordId word,
                        Validity wanted) {
    return OriginWalk(facts, cfg, ins, wanted).run(inst, after, word);
}

std::vector<WordQuestion>& word_questions() {
    static std::vector<WordQuestion> questions;
    return questions;
}

// Of a Hard word the Hard inputs are wanted: an Arbitrary one beside them is not what made it Hard.
static Validity best_wanted(Validity found) {
    return found == Validity::Hard ? Validity::Arbitrary : Validity::Defined;
}

void answer_word_questions(const WordFacts& facts, const cfg::GuestCfg& cfg,
                           std::span<const Rdna2Inst> ins) {
    constexpr size_t kMostLosses = 200;
    for (size_t i = 0; i < std::min(facts.losses().size(), kMostLosses); ++i) {
        const WordFacts::Loss& loss = facts.losses()[i];
        const bool at_entry = loss.inst == UINT32_MAX;
        std::fprintf(stderr, "why-lost %zu/%zu %s=%u word=%s known-in=%s\n", i + 1,
                     facts.losses().size(), at_entry ? "entry-pc" : "written-pc",
                     ins[at_entry ? cfg.blocks[loss.block].first : loss.inst].pc,
                     word_name(loss.word).c_str(), lane_set(loss.still).c_str());
    }
    for (const WordQuestion& question : word_questions()) {
        const auto at = std::ranges::find(ins, question.pc, &Rdna2Inst::pc);
        if (at == ins.end()) continue;
        const auto inst = static_cast<uint32_t>(at - ins.begin());
        const uint32_t block = block_of(cfg, inst);
        const Validity validity = facts.validity(block, inst, question.word);
        const LaneSet exec = facts.exec_before(inst);
        const WordFact fact = facts.fact(facts.facts_at(block, inst), question.word);
        std::fprintf(stderr, "why-word pc=%u word=%s exec=%s defined-in=%s in-exec=%s validity=%s%s%s\n",
                     question.pc, word_name(question.word).c_str(), lane_set(exec).c_str(),
                     lane_set(fact.defined_in).c_str(),
                     validity_name(facts.lanes().validity(fact, exec)), validity_name(validity),
                     validity == Validity::Defined ? "" : " reason=",
                     validity == Validity::Defined ? ""
                                                   : fact_origin(facts, cfg, ins, inst, false,
                                                                 question.word,
                                                                 best_wanted(validity))
                                                         .c_str());
    }
}

void answer_first_loss(const WordFacts& facts, const cfg::GuestCfg& cfg,
                       std::span<const Rdna2Inst> ins, uint32_t block, std::set<size_t>& told) {
    for (size_t i = 0; i < word_questions().size(); ++i) {
        const WordQuestion& question = word_questions()[i];
        const auto at = std::ranges::find(ins, question.pc, &Rdna2Inst::pc);
        const auto inst = static_cast<uint32_t>(at - ins.begin());
        if (at == ins.end() || block_of(cfg, inst) != block) continue;
        const Validity validity = facts.validity(block, inst, question.word);
        if (validity == Validity::Defined) continue;
        // Arbitrary and Hard are two losses with a cause each.
        const bool hard = validity == Validity::Hard;
        if (!told.insert(2 * i + (hard ? 1 : 0)).second) continue;
        std::fprintf(
            stderr, "why-first pc=%u word=%s validity=%s reason=%s\n", question.pc,
            word_name(question.word).c_str(), validity_name(validity),
            fact_origin(facts, cfg, ins, inst, false, question.word, best_wanted(validity)).c_str());
    }
}

}   // namespace prosper::gpu::ir::analysis
