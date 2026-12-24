// transfer.hpp -- applies one Step to the facts.
#pragma once

#include "gpu/recompiler/ir/analysis/lane_sets.hpp"
#include "gpu/recompiler/ir/analysis/steps.hpp"
#include "gpu/recompiler/ir/analysis/word_fact.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

using FactState = std::vector<WordFact>;   // by StateWords index

// Whether a word written by `rule` keeps something of what it held.
bool keeps_old_value(WriteRule rule);

// The join of a list of reads: the lanes in which every one of them is Defined, or not Hard.
struct SourceFacts {
    LaneSet defined_in = kAllLanes;
    LaneSet no_hard_in = kAllLanes;
    bool unproven_resource = false;   // no Arbitrary lane is acceptable
    bool mask = false;   // a source was half of a lane mask, or a pair prosper has as a Bool alone
    bool every_pair_has_bool = true;   // of the 64-bit sources (Domain::DataAndBool or a mask)
    bool loaded = false;
    // The EXEC a vector instruction works under is Arbitrary; the lanes its other sources are
    // Defined in.
    bool exec_arbitrary = false;
    LaneSet own_defined_in = kAllLanes;
};
// `exec` is the set EXEC enables before the instruction.
void add_source(SourceFacts& into, const StepProgram& program, const LaneSets& lanes, LaneSet exec,
                const FactState& state, const WordRead& read);
void apply_step(const StepProgram& program, const Step& step, const LaneSets& lanes, LaneSet exec,
                FactState& state);

}   // namespace prosper::gpu::ir::analysis
