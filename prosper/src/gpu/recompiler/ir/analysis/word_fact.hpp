// word_fact.hpp -- the lattice of the register-validity analysis (ADR 0038, plan step 8b).
//
// Facts descend while the solver runs: `Defined in every lane` is the top and `Hard in every lane`
// the bottom. A join (LaneSets::join) is the meet of that order.
#pragma once

#include <cstdint>

namespace prosper::gpu::ir::analysis {

// The set of lanes an EXEC value enables: a canonical ExecValue id, or one of the two constants.
// "All" is every lane the region was entered with.
using LaneSet = uint32_t;
inline constexpr LaneSet kNoLanes = UINT32_MAX;
inline constexpr LaneSet kAllLanes = UINT32_MAX - 1;
// Only in an entry fact (WordFacts::EntryFact): the lanes of the EXEC the region is entered with,
// for a caller that has no name for them yet.
inline constexpr LaneSet kEntryLanes = UINT32_MAX - 2;

// Defined: prosper holds the hardware value. Arbitrary: hardware holds a value nothing constrains
// and prosper holds one it could have held. Hard: hardware holds a real value prosper does not
// know. The join of two is the later.
enum class Validity : uint8_t { Defined, Arbitrary, Hard };
constexpr Validity join(Validity a, Validity b) {
    return a < b ? b : a;
}
const char* validity_name(Validity validity);

// What prosper holds of a scalar word, whatever the guest wrote there. A Wave64 lane mask is a pair;
// prosper may keep it as one Bool per lane and no dwords, and then one half of it cannot be read.
// In that order: the dword; the dword, and the pair's Bool with it (s_cselect_b64 selects Bools
// when both sources have one, and then its result has no dwords); one half of a mask that is only a
// Bool; nothing any read can use. A pair of plain dwords can be read as a mask.
enum class Domain : uint8_t { Data, DataAndBool, MaskLo, MaskHi, Ambiguous };
constexpr bool holds_dword(Domain domain) {
    return domain <= Domain::DataAndBool;
}
constexpr Domain join(Domain a, Domain b) {
    if (!holds_dword(a) && !holds_dword(b) && a != b) return Domain::Ambiguous;
    return a < b ? b : a;
}

// One state word at one program point, as two thresholds over lane sets:
//   lanes in `defined_in`                 are Defined,
//   lanes in `no_hard_in`                 are Defined or Arbitrary,
//   every other lane                      may be Hard.
// defined_in lies within no_hard_in. ADR 0038 writes the same fact as {inside, outside, owner};
// that form has no unique join when the two sides have nested owners and different outsides.
// A scalar word has one value and no lanes: a set S then means "whenever S is not empty", which
// is what a read confined to S's lanes needs.
//
// `mask` says which lane mask a MaskLo or MaskHi word is a half of. prosper keeps a mask as one
// Bool per lane, so two halves are a mask only when they are halves of the same one; a spill can
// separate them. A dword has a name only where a region is entered with a mask prosper has one
// dword of. The names are SSA names. CONFIDENCE: HIGH -- two words with one name hold halves
// of one dynamic mask: every way back to the write that makes the name passes a block also entered
// without it, whose join renames what the last instance left (WordFacts::join_masks).
inline constexpr uint32_t kNoMask = 0;   // the word is a dword
inline constexpr uint32_t kUnknownMask = UINT32_MAX;   // a half of a mask nothing names
inline constexpr uint32_t kEntryMask = 1;   // EXEC as the region is entered
// Any other mask the region is entered with: plus the number of its low word.
inline constexpr uint32_t kEntryMasks = 0x40000000u;
struct WordFact {
    LaneSet defined_in = kNoLanes;
    LaneSet no_hard_in = kNoLanes;
    Domain domain = Domain::Data;
    bool loaded = false;   // provenance: the value (or an operand of it) came from memory
    uint32_t mask = kNoMask;

    bool operator==(const WordFact&) const = default;
};

constexpr WordFact uniform_fact(Validity validity, Domain domain = Domain::Data) {
    WordFact fact;
    if (validity == Validity::Defined) fact.defined_in = kAllLanes;
    if (validity != Validity::Hard) fact.no_hard_in = kAllLanes;
    fact.domain = domain;
    return fact;
}

}   // namespace prosper::gpu::ir::analysis
