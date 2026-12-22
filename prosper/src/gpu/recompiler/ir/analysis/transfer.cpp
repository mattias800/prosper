// transfer.cpp -- see transfer.hpp. Each rule is stated once, for one threshold of a fact (the
// lanes that are Defined, or the lanes that are not Hard), and applied to both.
#include "gpu/recompiler/ir/analysis/transfer.hpp"

namespace prosper::gpu::ir::analysis {

namespace {

// A read of a word in a domain it cannot be read in answers nothing.
bool domain_readable(const WordRead& read, Domain low, Domain high) {
    if (read.any_domain) return true;
    if (read.pair_hi == kNoWord) return low == Domain::Data;
    return (low == Domain::Data || low == Domain::MaskLo) &&
           (high == Domain::Data || high == Domain::MaskHi);
}

// The lanes in which a word is good after a write under `exec`, when `source` are the lanes in
// which the inputs are good and `old` those in which the old word was. CONFIDENCE: HIGH -- a lane
// inside EXEC gets the inputs' status and a lane outside it keeps its own.
LaneSet written_lanes(const LaneSets& lanes, WriteRule rule, LaneSet old, LaneSet source,
                      LaneSet exec) {
    switch (rule) {
        case WriteRule::Assign: return source;
        case WriteRule::LaneComplete:
            if (exec != kNoLanes && lanes.within(exec, source)) return lanes.unite(old, exec);
            // Inside `source` every lane is good: it is written there. Otherwise only the lanes
            // good on both sides are known.
            if (exec != kNoLanes && source != kNoLanes && lanes.within(source, exec)) return source;
            return lanes.meet(old, source);
        case WriteRule::LanePartial:
            if (exec != kNoLanes && lanes.within(exec, source)) return old;
            return lanes.meet(old, source);
        // Lanes outside EXEC produce a zero bit, so the mask is known when the active ones are.
        case WriteRule::LaneMask:
            return exec != kNoLanes && lanes.within(exec, source) ? kAllLanes : kNoLanes;
        // With EXEC empty v_readfirstlane takes lane 0, whose value no fact about EXEC's lanes
        // describes: the result is known while EXEC is not empty.
        case WriteRule::FirstLane:
            if (source == kAllLanes) return kAllLanes;
            return exec != kNoLanes && lanes.within(exec, source) ? exec : kNoLanes;
        case WriteRule::MayWrite: return lanes.meet(old, source);
    }
    return kNoLanes;
}

Domain written_domain(const WordWrite& write, const SourceFacts& source) {
    return write.half != Domain::Data && (write.always_mask || source.mask) ? write.half
                                                                            : Domain::Data;
}

void write_word(const WordWrite& write, const SourceFacts& source, const LaneSets& lanes,
                LaneSet exec, WordFact& fact) {
    const WordFact old = fact;
    fact.defined_in = written_lanes(lanes, write.rule, old.defined_in, source.defined_in, exec);
    fact.no_hard_in = written_lanes(lanes, write.rule, old.no_hard_in, source.no_hard_in, exec);
    // `unite` picks one of several valid subsets, so the two thresholds can part; a Defined lane
    // is never Hard.
    if (!lanes.within(fact.defined_in, fact.no_hard_in)) fact.no_hard_in = fact.defined_in;
    const bool keeps_old = write.rule != WriteRule::Assign && write.rule != WriteRule::LaneMask &&
                           write.rule != WriteRule::FirstLane;
    fact.loaded = write.loaded || source.loaded || (keeps_old && old.loaded);
    fact.domain = written_domain(write, source);
    if (write.rule == WriteRule::MayWrite) fact.domain = join(fact.domain, old.domain);
}

// Writing one dword over half of a lane mask leaves a pair that is neither a mask nor two dwords.
void orphan_other_half(const StepProgram& program, const WordWrite& write, FactState& state) {
    if (write.half != Domain::Data || write.word > kExecWord + 1) return;
    const uint16_t other = program.words.index(static_cast<WordId>(write.word ^ 1u));
    if (other != kNoWord && state[other].domain != Domain::Data)
        state[other].domain = Domain::Ambiguous;
}

}   // namespace

void add_source(SourceFacts& into, const StepProgram& program, const LaneSets& lanes,
                const FactState& state, const WordRead& read) {
    if (read.word == kUnknownWord || read.pair_hi == kUnknownWord) {
        into.defined_in = into.no_hard_in = kNoLanes;
        return;
    }
    WordFact fact = state[program.words.index(read.word)];
    if (read.resource) {
        into.unproven_resource |= fact.defined_in != kAllLanes || fact.domain != Domain::Data;
        if (into.unproven_resource) into.no_hard_in = into.defined_in;
        return;
    }
    const Domain low = fact.domain;
    Domain high = Domain::Data;
    if (read.pair_hi != kNoWord) {
        const WordFact& upper = state[program.words.index(read.pair_hi)];
        high = upper.domain;
        fact.defined_in = lanes.meet(fact.defined_in, upper.defined_in);
        fact.no_hard_in = lanes.meet(fact.no_hard_in, upper.no_hard_in);
        fact.loaded |= upper.loaded;
    }
    if (!domain_readable(read, low, high)) fact.defined_in = fact.no_hard_in = kNoLanes;
    if (read.every_lane) {
        if (fact.defined_in != kAllLanes) fact.defined_in = kNoLanes;
        if (fact.no_hard_in != kAllLanes) fact.no_hard_in = kNoLanes;
    }
    if (read.must_be_defined) fact.no_hard_in = fact.defined_in;
    into.defined_in = lanes.meet(into.defined_in, fact.defined_in);
    into.no_hard_in = lanes.meet(into.no_hard_in, fact.no_hard_in);
    if (into.unproven_resource) into.no_hard_in = into.defined_in;
    into.mask |= low != Domain::Data || high != Domain::Data;
    into.loaded |= fact.loaded;
}

void apply_step(const StepProgram& program, const Step& step, const LaneSets& lanes, LaneSet exec,
                FactState& state) {
    if (step.unknown) {
        for (WordFact& fact : state) fact = WordFact{kNoLanes, kNoLanes, Domain::Ambiguous, false};
        return;
    }
    if (!step.write_count) return;
    // Every source is read before any result is written: a destination may be a source.
    SourceFacts first, all;
    const auto reads = program.reads_of(step);
    for (size_t i = 0; i < reads.size(); ++i) {
        add_source(all, program, lanes, state, reads[i]);
        if (i == 0) first = all;
    }
    for (const WordWrite& write : program.writes_of(step)) {
        const SourceFacts& source = write.first_read_only ? first : all;
        const uint16_t index = program.words.index(write.word);
        if (write.last == kNoWord) {
            if (index == kNoWord) continue;
            write_word(write, source, lanes, exec, state[index]);
            orphan_other_half(program, write, state);
            continue;
        }
        for (size_t i = index; i < program.words.size() && program.words.word(i) <= write.last; ++i)
            write_word(write, source, lanes, exec, state[i]);
    }
}

}   // namespace prosper::gpu::ir::analysis
