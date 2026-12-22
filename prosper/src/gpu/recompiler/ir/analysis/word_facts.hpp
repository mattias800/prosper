// word_facts.hpp -- the register-validity analysis: one fixpoint per program region, stored at
// block entries and replayed inside a block on demand (ADR 0038 Decision 4).
//
// Shadow only (plan step 8b): nothing in emission reads it. It is a pure function of the program,
// its launch facts and the options, and allocates no SPIR-V id.
#pragma once

#include "gpu/recompiler/ir/analysis/joins.hpp"
#include "gpu/recompiler/ir/analysis/lane_sets.hpp"
#include "gpu/recompiler/ir/analysis/steps.hpp"
#include "gpu/recompiler/ir/analysis/transfer.hpp"
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

// Deliberate losses, for naming the fact an older model lost: a verdict that only holds without
// one of them is due to it. All off in the analysis itself.
struct WordFactAblations {
    bool drop_owners_at_entries = false;   // keep only facts about every lane at a block entry
    bool full_exec_has_owner = false;   // an EXEC that enables every lane is a set of its own
    bool loop_written_hard = false;   // a word a loop writes is Hard at the loop's header
    bool no_exec_empty_edges = false;   // treat an EXEC-empty edge like any other
    bool one_sided = false;   // a fact cannot say "arbitrary outside the lanes it is defined in"
};

struct WordFactOptions {
    uint32_t wave_size = 64;
    bool native_interpolation = false;
    bool entry_exec_full = true;   // LaneSets::entry_full
    WordFactAblations ablations;
};

class WordFacts {
public:
    // The fact a word has when the region is entered. EXEC is Defined whatever it answers.
    using EntryFact = std::function<WordFact(WordId)>;

    // `cfg` and `ins` must outlive this; `values` was built from them.
    WordFacts(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
              const cfg::ExecValues& values, const EntryFact& entry,
              const WordFactOptions& options);

    const LaneSets& lanes() const { return lanes_; }
    const StepProgram& program() const { return program_; }

    // Null for an unreachable block.
    const FactState* facts_at_entry(uint32_t block) const;
    // The facts immediately before instruction `inst` of `block`.
    FactState facts_at(uint32_t block, uint32_t inst) const;
    // The set EXEC enables immediately before an instruction.
    LaneSet exec_before(uint32_t inst) const;
    LaneSet exec_after(uint32_t inst) const { return lanes_.of(values_.exec_after[inst]); }
    // A word the program never names keeps its entry fact.
    WordFact fact(const FactState& state, WordId word) const;
    // What the active lanes of `inst` read in `word`. The convenience form of the calls above.
    Validity validity(uint32_t block, uint32_t inst, WordId word) const;
    // The same immediately after it, for the lanes active then.
    Validity validity_after(uint32_t block, uint32_t inst, WordId word) const;

    // The same for every source of an instruction that writes a lane mask (its first read is EXEC,
    // which says which lanes read and is not a source).
    Validity source_validity(uint32_t block, uint32_t inst) const;

    size_t transfers() const { return transfers_; }   // block transfers until the fixpoint

private:
    void solve();
    FactState join(uint32_t block) const;
    void run_block(uint32_t block, uint32_t end, FactState& state) const;
    void ablate_entry(uint32_t block, FactState& state) const;
    void find_loop_writes();

    const cfg::GuestCfg& cfg_;
    const cfg::ExecValues& values_;
    WordFactOptions options_;
    LaneSets lanes_;
    StepProgram program_;
    EntryFact entry_fact_;
    FactState launch_;
    std::vector<FactState> entry_, exit_;   // per block; empty until it is reached
    std::vector<std::vector<bool>> loop_writes_;   // per block; ablation only
    size_t transfers_ = 0;
};

}   // namespace prosper::gpu::ir::analysis
