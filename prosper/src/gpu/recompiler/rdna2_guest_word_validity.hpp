// rdna2_guest_word_validity.hpp -- the question the dispatcher's solvers ask when a validity
// analysis answers it for them, instead of their own relay marks (DispatchValidity, plan step 9).
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <set>

namespace prosper::gpu {

class GuestWordValidity {
public:
    virtual ~GuestWordValidity() = default;
    // Whether the guest program wrote (or hardware loaded) `word` on every path to `in`. `in` is an
    // element of the region's instruction vector. `word` is a scalar register number, or
    // kRelayedScc.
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

}   // namespace prosper::gpu
