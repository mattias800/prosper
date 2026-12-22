// region_entry.hpp -- what a dispatcher region starts from, in the words of the validity analysis.
//
// A program's first region starts from its launch state, a phase after a barrier from what the
// phase before it handed on. Both arrive as the RegState the dispatcher copies into its Function
// variables, so one rule covers them: a word is as good as the value the variables receive.
// Shadow only (IR_CONTROL_FLOW_PLAN.md step 9): nothing in emission reads it.
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <array>
#include <cstdint>
#include <set>

namespace prosper::gpu {
struct RegState;
}

namespace prosper::gpu::dispatcher::shadow {

struct RegionEntry {
    std::array<ir::analysis::WordFact, ir::analysis::kWordIds> words{};
    ir::analysis::WordFactOptions options;

    // Holds a copy of `words`, so it may outlive this.
    ir::analysis::WordFacts::EntryFact fact() const {
        return [words = words](ir::analysis::WordId word) {
            return word < words.size() ? words[word] : ir::analysis::WordFact{};
        };
    }
};

// `entry_exec` is the set the region's first EXEC enables (LaneSets::of the value before its first
// instruction): a VGPR proved in the lanes of that EXEC alone is stated in it.
// `direct_descriptors` are the SGPRs the resource table binds; RegState does not list them.
RegionEntry region_entry(const RegState& initial, uint32_t wave_size,
                         const std::set<int>& direct_descriptors, ir::analysis::LaneSet entry_exec);
// The options alone, which the caller needs to build the lane sets.
ir::analysis::WordFactOptions region_options(const RegState& initial, uint32_t wave_size);

}   // namespace prosper::gpu::dispatcher::shadow
