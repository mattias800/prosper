// steps.hpp -- what one instruction does to the facts, compiled once per program.
//
// A Step is a list of reads and writes over state words. All ISA knowledge is in the builders
// (step_scalar.cpp, step_vector.cpp, step_memory.cpp), which read rdna2_instruction_effects; the
// transfer (transfer.cpp) knows only these shapes, so the solver can replay a block without
// looking at an opcode.
#pragma once

#include "gpu/recompiler/ir/analysis/state_words.hpp"
#include "gpu/recompiler/ir/analysis/word_fact.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

struct WordRead {
    WordId word = kNoWord;
    WordId pair_hi = kNoWord;   // the high word of a 64-bit read, which alone may be a lane mask
    bool every_lane = false;   // the instruction can read any lane's value, not only its own
    // Only a Defined value is acceptable: a scalar address input, or any input of an access that
    // has a side effect. Arbitrary counts as Hard (ADR 0038 Decision 5, #5193).
    bool must_be_defined = false;
    // A descriptor or base pointer word. The emitter binds what the resource table resolved, or
    // refuses, and never reads the word, so it cannot spoil a load at a Defined address (its
    // provenance is ADR 0027's analysis). An arbitrary address does need it Defined (#5193).
    bool resource = false;
    bool any_domain = false;   // the bits of half a lane mask are what the instruction wants
};

enum class WriteRule : uint8_t {
    Assign,   // a scalar result: the join of the sources
    LaneComplete,   // every lane in EXEC receives a whole new word
    LanePartial,   // every lane in EXEC receives a word that keeps part of the old one
    LaneMask,   // a compare or carry: one bit per lane in EXEC, zero elsewhere
    FirstLane,   // a scalar taken from one active lane
    MayWrite,   // the word may or may not be written, or one lane of it is, whatever EXEC is
};

struct WordWrite {
    WordId word = kNoWord;
    WordId last = kNoWord;   // MayWrite: the last word of a range chosen at run time
    WriteRule rule = WriteRule::Assign;
    // The result depends on the step's first read alone (s_and_saveexec's saved mask is the old
    // EXEC, which its builder reads first).
    bool first_read_only = false;
    // MaskLo/MaskHi: the word is that half of a 64-bit result, which is a mask if a source was.
    // `always_mask` marks a result that is one whatever the sources were.
    Domain half = Domain::Data;
    bool always_mask = false;
    bool loaded = false;
};

struct Step {
    uint32_t first_read = 0, read_count = 0;
    uint32_t first_write = 0, write_count = 0;
    // The effects table does not describe the instruction, or it moves EXEC in a way the lane
    // sets do not model: every word becomes Hard.
    bool unknown = false;
};

struct StepOptions {
    uint32_t wave_size = 64;
    bool native_interpolation = false;   // VINTRP is lowered to native fragment inputs
};

struct StepProgram {
    std::vector<Step> steps;   // per instruction
    std::vector<WordRead> reads;
    std::vector<WordWrite> writes;
    StateWords words;

    std::span<const WordRead> reads_of(const Step& step) const {
        return std::span(reads).subspan(step.first_read, step.read_count);
    }
    std::span<const WordWrite> writes_of(const Step& step) const {
        return std::span(writes).subspan(step.first_write, step.write_count);
    }
};

StepProgram build_steps(std::span<const Rdna2Inst> ins, const StepOptions& options);

}   // namespace prosper::gpu::ir::analysis
