// value_uses.hpp -- which scalar words a program reads as values.
//
// A descriptor or base pointer word is read, but not as a value: the emitter binds what the
// resource table resolved. A move or a scalar operation passes the question on to its result, so a
// word that is copied and then used as a descriptor is not a value either. This is liveness in
// which only a value use makes a word live, and an instruction whose results are not live uses
// nothing.
//
// The unsafe error is to miss a use: the stage shell would not supply the word, and the
// missing-register-read alarm would say nothing. What the steps do not describe counts as a use.
// `ins` is the code of the module: a use behind a branch out of it is in no module.
#pragma once

#include "gpu/recompiler/ir/analysis/steps.hpp"

#include <array>
#include <bitset>
#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

// By word number, 0..kSccWord. VGPRs are not followed: every vector instruction is a use.
using ScalarWords = std::bitset<kSccWord + 1>;

// Every scalar word one instruction can read, for whatever purpose, descriptors and SCC included.
// What the step does not describe is answered from the operands, too wide rather than too narrow.
ScalarWords scalar_reads(const Rdna2Inst& in, const StepProgram& program, const Step& step);

// What makes a word used.
enum class Use {
    Value,
    ValueOrResource,   // also its place in a descriptor or a base pointer
    AnyRead,   // also a read by an instruction whose own result reaches no use
};

class ValueUses {
public:
    ValueUses(std::span<const Rdna2Inst> ins, const StepOptions& options, Use kind = Use::Value);

    // The words whose value at entry can reach a use.
    const ScalarWords& at_entry() const { return entry_; }
    // Whether the value instruction `inst` reads in `word` can reach a use. True for a word the
    // steps do not say it reads.
    bool reads_value(uint32_t inst, WordId word) const;
    // Whether `inst` does anything but compute scalar words that never reach a use. A loop that
    // feeds a word only to itself does not use it.
    bool has_effect(uint32_t inst) const;
    // The words whose value after `inst` can reach a use.
    const ScalarWords& live_after(uint32_t inst) const { return after_[inst]; }
    // The same before `inst`.
    ScalarWords live_before(uint32_t inst) const;

private:
    struct Effect {
        ScalarWords values, resources, kills;
        bool passes_on = false;   // uses its values only if a result is used
        ScalarWords results;
        // A 64-bit move, select or logical operation: word h of the result needs word h of the
        // sources only. `half_result` is its low word, or kNoWord.
        std::array<ScalarWords, 2> halves;
        WordId half_result = kNoWord;
    };
    static Effect effect_of(const Rdna2Inst& in, const StepProgram& program, const Step& step);
    static bool used(const Effect& effect, const ScalarWords& after) {
        return !effect.passes_on || (effect.results & after).any();
    }
    // The values a used instruction needs, given the words live after it.
    static ScalarWords needed(const Effect& effect, const ScalarWords& after);
    void solve(std::span<const Rdna2Inst> ins);

    std::vector<Effect> effects_;
    std::vector<ScalarWords> after_;   // per instruction: the words live after it
    ScalarWords entry_;
};

}   // namespace prosper::gpu::ir::analysis
