// dispatch_fact_census.hpp -- the shadow check for IR_CONTROL_FLOW_PLAN.md step 9: every validity
// fact plan_facts computed for a dispatcher region is asked again of one WordFacts, solved over the
// region's own blocks from the region's own entry state, and the two answers are compared.
//
// The unit is a reader: an instruction that can still see the value a word has at a block entry,
// or, for the plan's per-pc proofs, the instruction the proof is about. A difference about a value
// nobody reads is not a case. Nothing here is read by emission; without an active census the hook
// costs one comparison.
#pragma once

#include "gpu/recompiler/dispatcher/shadow/plan_answers.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace prosper::gpu::dispatcher::shadow {

using ir::analysis::Validity;
using ir::analysis::WordCompare;
using ir::analysis::WordId;

// What the analysis answers conservatively, when that is where the disagreement starts. Kept apart
// so that these do not hide the others. SpillSlot: a lane chosen at run time, which may be any
// slot of the VGPR. MaskHalf: one half of a lane mask read as a dword. Addtid: a ds_*_addtid_b32.
enum class FactGap : uint8_t { None, SpillSlot, MaskHalf, Addtid };
inline constexpr size_t kFactGaps = 4;
const char* fact_gap_name(FactGap gap);

struct FactCase {
    FactField field = FactField::ScalarWord;
    WordCompare compare = WordCompare::Equal;
    FactGap gap = FactGap::None;
    uint32_t block_pc = 0;   // the block entry the facts are about; a per-pc proof has its own pc
    uint32_t pc = 0;   // the reader
    WordId word = ir::analysis::kNoWord;
    bool pair = false;   // read as a 64-bit operand
    Validity plan = Validity::Hard, analysis = Validity::Hard;
    // The reader is one the emitter refuses over a Hard value; the others pass its state on.
    bool strict = false;
    bool must_be_defined = false;   // it is refused over an Arbitrary one too
    bool resource = false;   // a descriptor or base pointer word, which is never read
    std::string reason;
};

// What a switch-over to the analysis would change at the reader itself, by the one admission rule
// of ADR 0038. A program may still not depend on it: its value can be dead, or the emitter may have
// a proof of its own (a relay waiver, a slot carry).
enum class FactEffect : uint8_t { None, Admits, Refuses };
const char* fact_effect_name(FactEffect effect);
FactEffect fact_effect(const FactCase& c);

struct FactRegion {
    uint32_t pc = 0, blocks = 0, wave_size = 0;
    bool resumed = false;   // a region that does not start at the program's first instruction
    bool refused = false;   // plan_facts refused it: its facts are incomplete and not compared
    bool compared = false;
    size_t equal = 0;   // readers and proofs with the same answer
    double microseconds = 0;   // the EXEC values, the lane sets, the steps and the fixpoint
};

class DispatchFactCensus {
public:
    DispatchFactCensus();
    ~DispatchFactCensus();
    DispatchFactCensus(const DispatchFactCensus&) = delete;
    DispatchFactCensus& operator=(const DispatchFactCensus&) = delete;
    static DispatchFactCensus* active();

    // Hides the census from a recompile it is not about.
    class Suspend {
    public:
        Suspend();
        ~Suspend();
        Suspend(const Suspend&) = delete;
        Suspend& operator=(const Suspend&) = delete;

    private:
        DispatchFactCensus* suspended_;
    };

    // One case per distinct (field, reader, word, answers); a program compiled again adds none.
    const std::vector<FactCase>& cases() const { return cases_; }
    const std::vector<FactRegion>& regions() const { return regions_; }
    size_t count(FactField field, WordCompare compare, FactGap gap) const;

    void region(const SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                const DispatchPlan& plan, bool solved);

private:
    friend class RegionComparison;
    using Key = std::tuple<FactField, uint32_t, WordId, bool, Validity, Validity>;
    std::map<Key, size_t> seen_;
    std::vector<FactCase> cases_;
    std::vector<FactRegion> regions_;
    DispatchFactCensus* previous_ = nullptr;
};

// The dispatcher's hook, called once plan_facts is done and before anything is emitted.
void observe_plan_facts(const SpirvCompute& b, const DispatchRequest& request,
                        const RegState& initial, const DispatchPlan& plan, bool solved);

}   // namespace prosper::gpu::dispatcher::shadow
