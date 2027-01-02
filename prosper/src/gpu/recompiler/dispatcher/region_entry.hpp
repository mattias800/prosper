// region_entry.hpp -- what a dispatcher region starts from, in the words of the validity analysis.
//
// A program's first region starts from its launch state, a phase after a barrier from what the
// phase before it handed on. Both arrive as the RegState the dispatcher copies into its Function
// variables, so one rule covers them: a word is as good as the value the variables receive.
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <array>
#include <cstdint>
#include <set>

namespace prosper::gpu {
struct RegState;
}

namespace prosper::gpu::dispatcher {

// The SGPRs that no launch of this program loads and that nothing before `pc` writes: any word is a
// possible one there. Empty except in the retry that lets a program read such words.
std::set<int> unloaded_scalars_at(const RegState& initial, uint32_t pc);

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

// A VGPR proved in the lanes of the current EXEC alone is stated in kEntryLanes.
// `direct_descriptors` are the SGPRs the resource table binds; RegState does not list them. `unloaded`
// is unloaded_scalars_at.
RegionEntry region_entry(const RegState& initial, uint32_t wave_size,
                         const std::set<int>& direct_descriptors = {},
                         const std::set<int>& unloaded = {});

// Tells the word census, if one is listening, what the code from `pc` on starts from. `launch`: a
// program begins, and what was seeded before no longer counts; else a phase of the same program.
void seed_word_census(const RegState& initial, uint32_t wave_size, uint32_t pc, bool launch);

}   // namespace prosper::gpu::dispatcher
