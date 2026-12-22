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

// Defined: prosper holds the hardware value. Arbitrary: hardware holds a value nothing constrains
// and prosper holds one it could have held. Hard: hardware holds a real value prosper does not
// know. The join of two is the later.
enum class Validity : uint8_t { Defined, Arbitrary, Hard };
constexpr Validity join(Validity a, Validity b) {
    return a < b ? b : a;
}
const char* validity_name(Validity validity);

// What the bits of a scalar word are. A Wave64 lane mask is a pair; prosper keeps it as one Bool
// per lane, so one half of it is not a readable dword. Data is below both halves (a pair of plain
// words can be read as a mask), and Ambiguous above them: nothing can read it.
enum class Domain : uint8_t { Data, MaskLo, MaskHi, Ambiguous };
constexpr Domain join(Domain a, Domain b) {
    if (a == b || b == Domain::Data) return a;
    return a == Domain::Data ? b : Domain::Ambiguous;
}

// One state word at one program point, as two thresholds over lane sets:
//   lanes in `defined_in`                 are Defined,
//   lanes in `no_hard_in`                 are Defined or Arbitrary,
//   every other lane                      may be Hard.
// defined_in lies within no_hard_in. ADR 0038 writes the same fact as {inside, outside, owner};
// that form has no unique join when the two sides have nested owners and different outsides.
// A scalar word has one value and no lanes: a set S then means "whenever S is not empty", which
// is what a read confined to S's lanes needs.
struct WordFact {
    LaneSet defined_in = kNoLanes;
    LaneSet no_hard_in = kNoLanes;
    Domain domain = Domain::Data;
    bool loaded = false;   // provenance: the value (or an operand of it) came from memory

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
