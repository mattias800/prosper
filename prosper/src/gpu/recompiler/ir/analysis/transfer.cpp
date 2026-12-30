// transfer.cpp -- see transfer.hpp. Each rule is stated once, for one threshold of a fact (the
// lanes that are Defined, or the lanes that are not Hard), and applied to both.
#include "gpu/recompiler/ir/analysis/transfer.hpp"

#include <algorithm>

namespace prosper::gpu::ir::analysis {

namespace {

// A read of a word in a domain it cannot be read in answers nothing. Two dwords are readable as a
// pair when both are data, or the halves of one lane mask.
bool domain_readable(const WordRead& read, const WordFact& low, const WordFact& high) {
    if (read.any_domain) return true;
    if (read.pair_hi == kNoWord) return holds_dword(low.domain);
    if (holds_dword(low.domain) && holds_dword(high.domain)) return true;
    return low.domain != Domain::MaskHi && low.domain != Domain::Ambiguous &&
           high.domain != Domain::MaskLo && high.domain != Domain::Ambiguous &&
           low.mask == high.mask && low.mask != kUnknownMask;
}

// The word a read names, or the slot's lane in what the whole VGPR is known to hold.
WordFact read_word_fact(const StepProgram& program, const FactState& state, const WordRead& read) {
    if (read.half != kNoWord && program.words.index(read.half) != kNoWord)
        return state[program.words.index(read.half)];
    WordFact fact = state[program.words.index(read.word)];
    if (read.whole == kNoWord) return fact;
    // Another lane of the VGPR may be from memory where this one is not: the slot knows its own.
    WordFact whole = state[program.words.index(read.whole)];
    whole.loaded = fact.loaded;
    if (whole.defined_in == kAllLanes) return whole;
    if (whole.no_hard_in == kAllLanes && fact.no_hard_in != kAllLanes) {
        fact = whole;
        fact.defined_in = kNoLanes;
    }
    return fact;
}

// The lanes in which a word is good after a write under `exec`, when `source` are the lanes in
// which the inputs are good and `old` those in which the old word was. CONFIDENCE: HIGH -- a lane
// inside EXEC gets the inputs' status and a lane outside it keeps its own.
LaneSet written_lanes(const LaneSets& lanes, const WordWrite& write, LaneSet old, LaneSet source,
                      LaneSet exec) {
    switch (write.rule) {
        case WriteRule::Assign: return source;
        case WriteRule::LaneComplete:
            if (exec != kNoLanes && lanes.within(exec, source)) return lanes.unite(old, exec);
            // Inside `source` every lane is good: it is written there. Otherwise only the lanes
            // good on both sides are known.
            if (exec != kNoLanes && source != kNoLanes && lanes.within(source, exec)) return source;
            return lanes.meet(old, source);
        // The lane is one of `scanned`, not always one of EXEC's.
        case WriteRule::ScannedLane:
            if (source == kAllLanes) return kAllLanes;
            if (!lanes.within(write.scanned, source)) return kNoLanes;
            return write.scanned_has_lane ? kAllLanes : exec;
        case WriteRule::BothHalves:   // both_halves() raises it to what the halves are
        case WriteRule::LaneMayWrite:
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
            if (const int lane = lanes.first_lane(exec);
                lane >= 0 && lanes.holds_lane(source, lane))
                return kAllLanes;
            return exec != kNoLanes && lanes.within(exec, source) ? exec : kNoLanes;
        case WriteRule::SureFirstLane:
            return exec != kNoLanes && lanes.within(exec, source) ? kAllLanes : kNoLanes;
        case WriteRule::MayWrite: return lanes.meet(old, source);
        case WriteRule::SlotLane:
            if (exec == kAllLanes) return source == kAllLanes ? kAllLanes : kNoLanes;
            [[fallthrough]];
        case WriteRule::SlotLanePartial:
            return source == kAllLanes || (exec != kNoLanes && lanes.within(exec, source))
                       ? old
                       : kNoLanes;
        case WriteRule::OfWhole:   // apply_step takes the VGPR's fact
        case WriteRule::Copy:   // write_word takes the read's own fact
        case WriteRule::Forget: return kNoLanes;
    }
    return kNoLanes;
}

Domain written_domain(const WordWrite& write, const SourceFacts& source, const LaneSets& lanes,
                      LaneSet exec) {
    if (write.half == Domain::Data) return Domain::Data;
    const bool bool_alone =
        source.mask || write.held == Held::Bool ||
        // CONFIDENCE: HIGH -- record_s_bfm_b64_scalar_data asks sreg_word_may_be_fabricated, the
        // mark of the whole word. What v_readfirstlane took from a VGPR known in EXEC's lanes only
        // is marked (its sreg_exec_scopes entry is not asked): the dwords are missing in every run.
        (write.held == Held::DwordsIfProved && source.defined_in != kAllLanes) ||
        (write.held == Held::DwordsIfDefined &&
         lanes.validity({source.defined_in, source.no_hard_in}, exec) != Validity::Defined) ||
        (write.held == Held::Selected && source.every_pair_has_bool);
    if (bool_alone) return write.half;
    return write.also_bool || (write.held == Held::Copied && source.every_pair_has_bool)
               ? Domain::DataAndBool
               : Domain::Data;
}

// The lane mask a step writes to `word`: s_*_saveexec writes two, a VOP3B carry may write VCC.
uint32_t written_mask(const Step& step, WordId word) {
    return step.mask_id + (word >= kExecWord ? 2u : word >= kVccWord ? 1u : 0u);
}

// Under an EXEC that is some value the program never fixed, every EXEC it can be is one hardware
// may have had (ADR 0038). A lane written with a Defined word is then Defined to whoever reads it
// under that same EXEC; which lanes have the new word and which the old depends on the choice, so
// nothing is Defined in any other set, and two arms never add up to one.
// CONFIDENCE: HIGH -- a Hard EXEC never gets here.
bool defined_under_any_exec(const WordWrite& write, const SourceFacts& source,
                            const LaneSets& lanes, LaneSet exec, const WordFact& old) {
    const bool keeps = write.rule == WriteRule::LanePartial ||
                       write.rule == WriteRule::LaneMayWrite || write.rule == WriteRule::BothHalves;
    return source.exec_arbitrary && exec != kNoLanes &&
           (keeps || write.rule == WriteRule::LaneComplete) &&
           lanes.within(exec, source.own_defined_in) &&
           (!keeps || lanes.within(exec, old.defined_in));
}

void write_word(const WordWrite& write, const Step& step, const SourceFacts& source,
                const LaneSets& lanes, LaneSet exec, WordFact& fact) {
    const WordFact old = fact;
    // The lane is written, whatever the others are: the slot is the new word.
    const bool this_lane = write.rule == WriteRule::SlotLane && exec != kAllLanes &&
                           lanes.holds_lane(exec, slot_lane(write.word));
    fact.defined_in = written_lanes(lanes, write, old.defined_in, source.defined_in, exec);
    fact.no_hard_in = written_lanes(lanes, write, old.no_hard_in, source.no_hard_in, exec);
    if (this_lane) {
        const auto good = [&](LaneSet set) {
            return lanes.holds_lane(set, slot_lane(write.word)) ? kAllLanes : kNoLanes;
        };
        fact.defined_in = good(source.defined_in);
        fact.no_hard_in = good(source.no_hard_in);
    }
    if (defined_under_any_exec(write, source, lanes, exec, old)) fact.defined_in = exec;
    // The bits a partial write keeps are data to it, and prosper has no dword for half a mask.
    if (write.rule == WriteRule::SlotLanePartial && !holds_dword(old.domain))
        fact.defined_in = fact.no_hard_in = kNoLanes;
    if (fact.defined_in != kAllLanes && write.lost == WordWrite::Lost::Narrowed)
        fact.defined_in = fact.no_hard_in = kNoLanes;
    // `unite` picks one of several valid subsets, so the two thresholds can part; a Defined lane
    // is never Hard.
    if (!lanes.within(fact.defined_in, fact.no_hard_in)) fact.no_hard_in = fact.defined_in;
    // A compare's or a carry's mask is about this wave's own lanes, whatever it compared.
    fact.loaded = write.loaded || (source.loaded && write.rule != WriteRule::LaneMask) ||
                  (keeps_old_value(write.rule) && !this_lane && old.loaded);
    fact.domain = written_domain(write, source, lanes, exec);
    // CONFIDENCE: MED -- a write of VCC's dwords from marked sources keeps them where a proof about
    // the block or the CFG says they are scalar data (vcc_b32_scalar_write_proven), and the Bool
    // alone where none does; a read of the dword is then refused. The analysis has no such proof, so
    // it speaks of the lanes in which the sources are Defined and says nothing of the others.
    if (write.held == Held::DwordsIfDefined && holds_dword(fact.domain))
        fact.no_hard_in = fact.defined_in;
    // CONFIDENCE: HIGH -- RegState::vcc outlives a write of either dword of VCC.
    if ((write.word == kVccWord || write.word == kVccWord + 1) && holds_dword(fact.domain))
        fact.domain = Domain::DataAndBool;
    fact.mask = holds_dword(fact.domain) ? kNoMask : written_mask(step, write.word);
    // The word may still hold what it held: a VGPR's lanes are data, but a slot's lane need not be.
    const bool may_be_old = write.rule == WriteRule::MayWrite ||
                            write.rule == WriteRule::LaneMayWrite ||
                            write.rule == WriteRule::SlotLanePartial ||
                            (write.rule == WriteRule::SlotLane && exec != kAllLanes && !this_lane);
    if (!may_be_old) return;
    fact.domain = join(fact.domain, old.domain);
    if (fact.mask != old.mask) fact.mask = kUnknownMask;
}

// A VGPR one half of which the step has written holds what its halves hold.
void both_halves(const StepProgram& program, const LaneSets& lanes, const FactState& state,
                 WordId vgpr, WordFact& fact) {
    const WordFact& low = state[program.words.index(vgpr_half(vgpr, 0))];
    const WordFact& high = state[program.words.index(vgpr_half(vgpr, 1))];
    const auto raise = [&](LaneSet WordFact::* threshold) {
        const LaneSet both = lanes.meet(low.*threshold, high.*threshold);
        if (lanes.within(fact.*threshold, both)) fact.*threshold = both;
    };
    raise(&WordFact::no_hard_in);
    raise(&WordFact::defined_in);
    if (!lanes.within(fact.defined_in, fact.no_hard_in)) fact.no_hard_in = fact.defined_in;
    fact.loaded = low.loaded || high.loaded;
}

}   // namespace

bool keeps_old_value(WriteRule rule) {
    switch (rule) {
        case WriteRule::LaneComplete:
        case WriteRule::LanePartial:
        case WriteRule::BothHalves:
        case WriteRule::OfWhole:
        case WriteRule::MayWrite:
        case WriteRule::LaneMayWrite:
        case WriteRule::SlotLane:
        case WriteRule::SlotLanePartial: return true;
        default: return false;
    }
}

void add_source(SourceFacts& into, const StepProgram& program, const LaneSets& lanes, LaneSet exec,
                const FactState& state, const WordRead& read) {
    if (read.word == kUnknownWord || read.pair_hi == kUnknownWord) {
        into.defined_in = into.no_hard_in = kNoLanes;
        return;
    }
    WordFact fact = read_word_fact(program, state, read);
    if (read.resource) {
        into.unproven_resource |= fact.no_hard_in != kAllLanes || !holds_dword(fact.domain);
        if (into.unproven_resource) into.no_hard_in = into.defined_in;
        return;
    }
    WordFact upper;
    const Domain low = fact.domain;
    if (read.pair_hi != kNoWord) upper = state[program.words.index(read.pair_hi)];
    const bool readable = domain_readable(read, fact, upper);
    if (read.pair_hi != kNoWord) {
        fact.defined_in = lanes.meet(fact.defined_in, upper.defined_in);
        fact.no_hard_in = lanes.meet(fact.no_hard_in, upper.no_hard_in);
        fact.loaded |= upper.loaded;
    }
    if (!readable) fact.defined_in = fact.no_hard_in = kNoLanes;
    if (read.every_lane) {
        if (fact.defined_in != kAllLanes) fact.defined_in = kNoLanes;
        if (fact.no_hard_in != kAllLanes) fact.no_hard_in = kNoLanes;
    }
    if (read.any_active_lane) {
        const auto all_or_none = [&](LaneSet set) {
            return exec != kNoLanes && lanes.within(exec, set) ? set : kNoLanes;
        };
        fact.defined_in = all_or_none(fact.defined_in);
        fact.no_hard_in = all_or_none(fact.no_hard_in);
    }
    if (read.taken_in != kAllLanes && read.taken_in != kNoLanes) {
        if (lanes.within(read.taken_in, fact.defined_in)) fact.defined_in = kAllLanes;
        if (lanes.within(read.taken_in, fact.no_hard_in)) fact.no_hard_in = kAllLanes;
    }
    if (read.must_be_defined) fact.no_hard_in = fact.defined_in;
    into.defined_in = lanes.meet(into.defined_in, fact.defined_in);
    into.no_hard_in = lanes.meet(into.no_hard_in, fact.no_hard_in);
    if (into.unproven_resource) into.no_hard_in = into.defined_in;
    into.mask |= !holds_dword(low) || !holds_dword(upper.domain);
    if (read.pair_hi != kNoWord) into.every_pair_has_bool &= low != Domain::Data;
    // SCC is one bit for the whole wave. A mask it selects, or a carry, names no lanes from memory.
    into.loaded |= fact.loaded && read.word != kSccWord;
}

void apply_step(const StepProgram& program, const Step& step, const LaneSets& lanes, LaneSet exec,
                FactState& state) {
    if (step.unknown) {
        for (WordFact& fact : state)
            fact = WordFact{kNoLanes, kNoLanes, Domain::Ambiguous, false, kUnknownMask};
        return;
    }
    if (!step.write_count) return;
    // Every source is read before any result is written: a destination may be a source. A spill's is
    // not, so the halves it moves can be read as they are written.
    const auto reads = program.reads_of(step);
    const auto sources = [&](size_t count, WordId half_of_last) {
        SourceFacts all;
        for (size_t i = 0; i < count; ++i) {
            WordRead read = reads[i];
            if (half_of_last != kNoWord && i + 1 == reads.size()) read.half = half_of_last;
            add_source(all, program, lanes, exec, state, read);
            if (i == 0 && step.any_exec_will_do) {
                all.exec_arbitrary = all.defined_in == kNoLanes && all.no_hard_in == kAllLanes;
                continue;
            }
            if (!all.exec_arbitrary) continue;
            SourceFacts own;
            add_source(own, program, lanes, exec, state, read);
            all.own_defined_in = lanes.meet(all.own_defined_in, own.defined_in);
        }
        return all;
    };
    SourceFacts first = sources(std::min<size_t>(reads.size(), 1), kNoWord);
    first.exec_arbitrary = false;
    const SourceFacts all = sources(reads.size(), kNoWord);
    WordFact copied;
    if (!reads.empty() && reads[0].word != kUnknownWord)
        copied = read_word_fact(program, state, reads[0]);
    for (const WordWrite& write : program.writes_of(step)) {
        const SourceFacts& source = write.first_read_only ? first : all;
        const SourceFacts moved =
            write.half_of_last == kNoWord ? source : sources(reads.size(), write.half_of_last);
        const uint16_t index = program.words.index(write.word);
        if (write.last == kNoWord) {
            if (index == kNoWord) continue;
            if (write.rule == WriteRule::Copy)
                state[index] = copied;
            else if (write.rule == WriteRule::OfWhole)
                state[index] = state[program.words.index(half_vgpr(write.word))];
            else
                write_word(write, step, moved, lanes, exec, state[index]);
            if (write.rule == WriteRule::BothHalves)
                both_halves(program, lanes, state, write.word, state[index]);
            continue;
        }
        for (size_t i = index; i < program.words.size() && program.words.word(i) <= write.last; ++i)
            write_word(write, step, source, lanes, exec, state[i]);
    }
}

}   // namespace prosper::gpu::ir::analysis
