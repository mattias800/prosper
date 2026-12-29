// steps.hpp -- what one instruction does to the facts, compiled once per program.
//
// A Step is a list of reads and writes over state words. All ISA knowledge is in the builders
// (step_scalar.cpp, step_vector.cpp, step_memory.cpp), which read rdna2_instruction_effects; the
// transfer (transfer.cpp) knows only these shapes, so the solver can replay a block without
// looking at an opcode.
#pragma once

#include "gpu/recompiler/ir/analysis/index_ranges.hpp"
#include "gpu/recompiler/ir/analysis/state_words.hpp"
#include "gpu/recompiler/ir/analysis/word_fact.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <set>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

struct WordRead {
    WordId word = kNoWord;
    WordId pair_hi = kNoWord;   // the high word of a 64-bit read, which alone may be a lane mask
    bool every_lane = false;   // the instruction can read any lane's value, not only its own
    // A lane can receive the value of another lane, but only of one that is in EXEC.
    bool any_active_lane = false;
    // Only a Defined value is acceptable: a scalar address input, or any input of an access that
    // has a side effect. Arbitrary counts as Hard (ADR 0038 Decision 5, #5193).
    bool must_be_defined = false;
    // A descriptor or base pointer word. The emitter binds what the resource table resolved, or
    // refuses, and never reads the word, so it cannot spoil a load at a Defined address (its
    // provenance is ADR 0027's analysis). At an arbitrary address a Hard one does: what the
    // access returns is then no value the guest could have had.
    bool resource = false;
    bool any_domain = false;   // the bits of half a lane mask are what the instruction wants
    // `word` is a lane slot and this the VGPR it is a lane of. What holds in every lane of the
    // VGPR holds in the slot; the VGPR can know more, when a join united two arms' lanes.
    WordId whole = kNoWord;
    // The half of the VGPR `word` that is all the instruction wants, where halves are tracked.
    WordId half = kNoWord;
    // The instruction takes the word in these lanes alone, and something else in the others.
    LaneSet taken_in = kAllLanes;
};

enum class WriteRule : uint8_t {
    Assign,   // a scalar result: the join of the sources
    LaneComplete,   // every lane in EXEC receives a whole new word
    LanePartial,   // every lane in EXEC receives a word that keeps part of the old one
    LaneMask,   // a compare or carry: one bit per lane in EXEC, zero elsewhere
    FirstLane,   // a scalar taken from one active lane
    SureFirstLane,   // the same, of an EXEC that is never empty
    ScannedLane,   // a scalar from one lane of WordWrite::scanned, which EXEC is within
    BothHalves,   // a VGPR one half of which was just written: it is as good as both halves are
    OfWhole,   // a half of a VGPR just written with bits that can come from either old half
    MayWrite,   // the word may or may not be written, or one lane of it is, whatever EXEC is
    LaneMayWrite,   // every lane in EXEC keeps its word or receives a whole new one
    Copy,   // the step's first read, whatever it holds: half a lane mask stays one
    // The lane slot of a VGPR written lane by lane: whether EXEC enables that lane is not known.
    SlotLane,   // the VGPR's write is LaneComplete
    SlotLanePartial,   // the VGPR's write keeps old bits, or M0 chose the VGPR
    Forget,   // overwritten with something no fact describes
};

// What prosper keeps of a scalar result, by the lowering that writes it (step_scalar.cpp).
enum class Held : uint8_t {
    BySource,   // the dwords, or the Bool alone where a source is one
    Copied,   // s_mov_b64: whatever the source pair is
    DwordsIfProved,   // the dwords when every source is Defined in all lanes, else the Bool alone
    DwordsIfDefined,   // the dwords when every source is Defined in EXEC's lanes, else the Bool
    Selected,   // s_cselect_b64: the Bool alone when every source pair has one
    Bool,   // the Bool alone
};

struct WordWrite {
    WordId word = kNoWord;
    WordId last = kNoWord;   // MayWrite: the last word of a range chosen at run time
    WriteRule rule = WriteRule::Assign;
    // The result depends on the step's first read alone (s_and_saveexec's saved mask is the old
    // EXEC, which its builder reads first).
    bool first_read_only = false;
    // Of a word that can be half a lane mask: which half, and when it is one.
    Domain half = Domain::Data;
    Held held = Held::BySource;
    bool also_bool = false;   // where the dwords are kept, the Bool is too
    bool loaded = false;
    // A half of a dword that a spill moves: of the step's last read it takes this half alone.
    WordId half_of_last = kNoWord;
    LaneSet scanned = kAllLanes;   // ScannedLane
    bool scanned_has_lane = false;   // ScannedLane: `scanned` is not empty, whatever EXEC is
    // WordFactAblations: a result an older model has only where it is Defined in every lane.
    enum class Lost : uint8_t {
        No,
        Narrowed,   // under any narrower EXEC
    } lost = Lost::No;
};

struct Step {
    uint32_t first_read = 0, read_count = 0;
    uint32_t first_write = 0, write_count = 0;
    uint32_t mask_id = 0;   // the first of the names of the lane masks it writes (WordFact::mask)
    // The effects table does not describe the instruction, or it moves EXEC in a way the lane
    // sets do not model: every word becomes Hard.
    bool unknown = false;
    // The first read is the EXEC that says which lanes the instruction works on. It is not one of
    // its sources; an EXEC a scalar instruction reads is.
    bool lanes_first = false;
    // Where that EXEC is Arbitrary, what is written under it can be Defined to whoever reads it
    // under the same EXEC (transfer.cpp).
    bool any_exec_will_do = false;
};

struct StepOptions {
    uint32_t wave_size = 64;
    bool native_interpolation = false;   // VINTRP is lowered to native fragment inputs
    bool guest_words = false;   // WordFactOptions
    std::set<WordId> followed_slots = {};
    // Of the same names in WordFactAblations.
    bool unruled_results = false, whole_vgprs = false, as_good_as_exec = false;
    bool lane_write_drops_vgpr = false;   // WordFactOptions
    bool vcc_dwords_need_proof = false;   // WordFactOptions
    std::span<const uint32_t> bool_vcc_halves = {};   // WordFactOptions
    std::span<const uint32_t> own_lane_readfirsts = {};   // WordFactOptions
    std::span<const uint32_t> never_empty_readfirsts = {};   // WordFactOptions
    // Per instruction, the slot a graphics stage's ds_*_addtid_b32 names or kUnknownWord. Empty
    // where they are plain LDS accesses (compute).
    std::span<const WordId> addtid_slots = {};
    const IndexRanges* relative_indices = nullptr;   // WordFactOptions
    uint32_t allocated_vgprs = 0;   // WordFactOptions
    std::span<const uint32_t> chosen_buffer_reads = {};   // WordFactOptions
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

// Instructions whose result the ScalarSourceMarks have no rule for, so they never call it complete
// under a narrowed EXEC. Each entry needs its own hand-checked program; the list only names
// census cases.
bool old_model_has_no_rule(const Rdna2Inst& in);

StepProgram build_steps(std::span<const Rdna2Inst> ins, const StepOptions& options);

}   // namespace prosper::gpu::ir::analysis
