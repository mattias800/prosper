// word_facts.hpp -- the register-validity analysis: one fixpoint per program region, stored at
// block entries and replayed inside a block on demand (ADR 0038 Decision 4).
//
// A pure function of the program, its launch facts and the options: it allocates no SPIR-V id. The
// census compares it with the emitter's marks (word_fact_census.hpp); emission asks it only through
// emission_facts.hpp.
#pragma once

#include "gpu/recompiler/ir/analysis/joins.hpp"
#include "gpu/recompiler/ir/analysis/index_ranges.hpp"
#include "gpu/recompiler/ir/analysis/lane_sets.hpp"
#include "gpu/recompiler/ir/analysis/steps.hpp"
#include "gpu/recompiler/ir/analysis/transfer.hpp"
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

// Deliberate losses, for naming the fact an older model lost: a verdict that only holds without
// one of them is due to it. All off in the analysis itself.
struct WordFactAblations {
    bool drop_owners_at_entries = false;   // keep only facts about every lane at a block entry
    // An EXEC that enables every lane is a set of its own, and a join forgets it.
    bool full_exec_owner_lost = false;
    // The result of an instruction the ScalarSourceMarks have no rule for is
    // Defined in every lane or Hard.
    bool unruled_results = false;
    bool loop_written_hard = false;   // a word a loop writes is Hard at the loop's header
    bool no_exec_empty_edges = false;   // treat an EXEC-empty edge like any other
    // A VGPR is one word: a write of 16 bits keeps the status of the rest.
    bool whole_vgprs = false;
    // A lane-wise result is no better than the EXEC it was written under.
    bool as_good_as_exec = false;
    // The lanes s_not_b64 exec, exec enables have nothing to do with those it disables.
    bool inverted_exec_unknown = false;
    bool lane_flags_unread = false;   // a bool in a VGPR says nothing about which lanes ran what
    bool one_sided = false;   // a fact cannot say "arbitrary outside the lanes it is defined in"
    bool operator==(const WordFactAblations&) const = default;
};

struct WordFactOptions {
    uint32_t wave_size = 64;
    bool native_interpolation = false;
    bool entry_exec_full = true;   // LaneSets::entry_full
    // A wave's lanes are numbered from 0 with none left out, and the host's are the same ones: a
    // compute wave. A mask then holds a lane by its number (known_lanes.hpp).
    bool lanes_from_zero = false;
    LaneNumberInV0 v0_at_entry = {};   // with lanes_from_zero
    // ds_*_addtid_b32 spills a VGPR to storage only it names (a graphics stage), and is not an
    // access to shared LDS.
    bool addtid_is_spill_slot = false;
    // The region finds every such slot unspilled, and nothing else uses LDS: a lane that reads one
    // before it spills gets what an earlier wave left there, a real word that nothing fixes.
    bool addtid_slots_unspilled = false;
    // Only ask whether a word is genuine: every scalar counts as a dword, also half of a lane mask.
    // For a reader that knows from elsewhere which of the two prosper holds (Domain).
    bool guest_words = false;
    // Lane slots to follow beside those the region reads: code after it may read them.
    std::set<WordId> followed_slots;
    std::set<WordId>
        entry_slots;   // lane slots that hold a genuine scalar when the region is entered
    // v_writelane leaves the lane's slot and no VGPR, as the emitter does. The guest keeps both.
    bool lane_write_drops_vgpr = false;
    // The VCC dwords of s_bfe_u64, which the emitter keeps only where a proof of its own holds, count
    // as the lane mask it keeps otherwise. The guest has the dword.
    bool vcc_dwords_need_proof = false;
    // The pcs, ascending, of each 32-bit logical op on one half of VCC that the emitter kept as lanes.
    // Any other keeps the dword when its sources are Defined numbers.
    std::vector<uint32_t> bool_vcc_halves;
    // The pcs, ascending, of each v_readfirstlane_b32 for which the emitter gives every lane its own
    // value instead of the first active lane's (rdna2_readfirst_route.hpp): what it writes is Hard.
    std::vector<uint32_t> own_lane_readfirsts;
    // The pcs, ascending, of each other one that leaves a number whatever EXEC is: some lane is always
    // on, or the emitter's form of it says what no lane gives (fragment_wave_minimum.hpp).
    std::vector<uint32_t> never_empty_readfirsts;
    // The pcs, ascending, of each load from a buffer the program chooses among those of a table
    // (SpirvCompute::chosen_buffer_reads): its descriptor words are no hazard.
    std::vector<uint32_t> chosen_buffer_reads;
    IndexRanges relative_indices;   // what M0 can be at a relative access; one left out: anything
    uint32_t allocated_vgprs = 0;   // the registers a relative access can reach; 0: not known
    WordFactAblations ablations;
    bool operator==(const WordFactOptions&) const = default;
};

// What a program or a phase of one starts from.
struct WordLaunch {
    std::array<WordFact, kWordIds> words{};
    WordFactOptions options;
    uint32_t pc = 0;
    bool operator==(const WordLaunch&) const = default;
};

class WordFacts {
public:
    // The fact a word has when the region is entered. EXEC is Defined whatever it answers. A lane
    // set in it is kNoLanes, kAllLanes or kEntryLanes.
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

    // The worst of what `inst` reads in `word`, each read in the lanes it can take a value from.
    // The old word of a partial write or an accumulator is read too. Empty for a word its step
    // does not list, a store's among them (memory_writes.hpp).
    std::optional<Validity> read_validity(uint32_t block, uint32_t inst, WordId word) const;

    // The same for every source of an instruction together; Hard for one nothing describes. The EXEC
    // that says which lanes a vector instruction works on is not a source.
    Validity source_validity(uint32_t block, uint32_t inst) const;
    // The lanes whose values an instruction may take: those of EXEC, or of the EXEC scanned for the
    // lane number, some of which may be off by now.
    LaneSet lanes_read(uint32_t inst) const;
    // `fact` in the lanes `inst` reads: v_readfirstlane_b32 reads one, whose number can be known.
    Validity validity_as_read(const WordFact& fact, uint32_t inst) const;

    size_t transfers() const { return transfers_; }   // block transfers until the fixpoint
    // A word that is not Defined at a block's entry, in the entry's EXEC, though it was at the end of
    // a block before it, or at this entry in an earlier round. In the order the solver found them:
    // it starts from the best facts, so the first are the causes and the rest follow round the
    // loops. Recorded only while record_word_losses() is set.
    struct Loss {
        uint32_t block = 0;
        WordId word = kNoWord;
        LaneSet still = kNoLanes;   // where it is known all the same
        uint32_t inst = UINT32_MAX;   // the instruction that wrote it so; none: lost at the entry
    };
    const std::vector<Loss>& losses() const { return losses_; }

private:
    void solve(std::span<const Rdna2Inst> ins);
    void note_losses(uint32_t block, const FactState& state);
    void note_hard_writes(uint32_t block, FactState state);
    FactState join(uint32_t block) const;
    void join_masks(uint32_t block, std::span<const IncomingEdge> edges, FactState& state) const;
    void run_step(uint32_t inst, FactState& state) const;
    void run_block(uint32_t block, uint32_t end, FactState& state) const;
    void ablate_entry(uint32_t block, FactState& state) const;
    void find_loop_writes();
    void find_edges(std::span<const Rdna2Inst> ins);
    void find_rewritten();

    const cfg::GuestCfg& cfg_;
    const cfg::ExecValues& values_;
    WordFactOptions options_;
    LaneSets lanes_;
    std::vector<WordId> addtid_slots_;   // StepOptions::addtid_slots
    StepProgram program_;
    EntryFact entry_fact_;
    FactState launch_;
    std::vector<FactState> entry_, exit_;   // per block; empty until it is reached
    std::map<uint32_t, std::vector<bool>> rewritten_;   // JoinTarget::rewritten, by header
    std::vector<std::pair<uint32_t, uint32_t>> exec_empty_edges_;   // {from, to}, sorted
    std::vector<std::pair<uint32_t, uint32_t>> never_taken_;   // likewise: lane 0 is known on
    std::map<uint32_t, std::vector<JoinTarget::MaskPhi>> mask_phis_;   // by block
    std::vector<std::vector<bool>> loop_writes_;   // per block; ablation only
    std::vector<Loss> losses_;
    size_t transfers_ = 0;
};

// For a tool that explains facts (shader_inspect --why-lost); false everywhere else.
bool& record_word_losses();

}   // namespace prosper::gpu::ir::analysis
