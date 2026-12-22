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

// The join of a list of reads: the lanes in which every one of them is Defined, or not Hard.
struct SourceFacts {
    LaneSet defined_in = kAllLanes;
    LaneSet no_hard_in = kAllLanes;
    bool unproven_resource = false;   // no Arbitrary lane is acceptable
    bool mask = false;   // a source was a 64-bit lane mask
    bool loaded = false;
};
void add_source(SourceFacts& into, const StepProgram& program, const LaneSets& lanes,
                const FactState& state, const WordRead& read);

// `exec` is the set EXEC enables before the instruction.
void apply_step(const StepProgram& program, const Step& step, const LaneSets& lanes, LaneSet exec,
                FactState& state);

}   // namespace prosper::gpu::ir::analysis
