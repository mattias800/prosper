// rdna2_guest_word_validity.hpp -- the question the dispatcher's tag solvers ask the validity
// analysis (dispatcher/guest_validity.hpp).
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <set>

namespace prosper::gpu {

struct RegState;
struct SpirvCompute;

inline constexpr int kSccOperand = 253;   // SCC, as an instruction names it as a source

class GuestWordValidity {
public:
    virtual ~GuestWordValidity() = default;
    // Whether the guest program wrote (or hardware loaded) `word` on every path to `in`. `in` is an
    // element of the region's instruction vector. `word` is a scalar register number, or
    // kSccOperand.
    virtual bool defined(const Rdna2Inst& in, int word) const = 0;
};

// The first scalar word `in` reads as data that the guest program defined and that no Function
// variable holds, or -1. The emitter then has nothing to read it from, whatever an analysis of the
// guest program says, so a region with such a read is refused.
struct KeptWords {
    const std::set<int>& scalar_words;
    const std::set<int>& pair_masks;   // the roots of the pairs held as lane masks
    bool scc = false;
};
int scalar_read_not_kept(const Rdna2Inst& in, const KeptWords& kept, const GuestWordValidity& guest,
                         uint32_t wave_size);

// Whether `in` reads a word that the guest defined and `state` has no value for: a scalar
// (RegState::lost_scalars), which would be lowered as zero, or a spilled one (lost_slots). The facts
// call what is computed from it genuine, so a mark is not enough.
bool reads_lost_word(const SpirvCompute& b, const RegState& state, const Rdna2Inst& in);

}   // namespace prosper::gpu
