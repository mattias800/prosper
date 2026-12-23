// trip_bound.hpp -- the diagnostic cap on dispatcher iterations.
#pragma once

#include <cstdint>

namespace prosper::gpu::dispatcher {

struct DispatchEmission;

// PROSPER_CFG_TRIP_BOUND=N — diagnostic only. Force the dispatcher out after N iterations.
//
// A dispatcher loop that never terminates hangs the GPU into a driver reset, which costs the
// whole process its compute backend and every later indirect draw. That failure is
// indistinguishable, from outside, from a shader that is merely slow or from a defect anywhere
// else in the submit. Bounding the loop turns "is this a non-terminating dispatcher?" into a
// one-run yes/no: if the device survives with a bound and dies without one, it is a loop.
//
// Unset, nothing is emitted and the module is byte-identical. It is NOT a fix — truncating a
// guest program's control flow produces wrong results by construction — which is why it is
// opt-in and says so.
class TripBound {
public:
    // Declares the counters, and prints the ordinal map, when a bound is armed.
    void declare(DispatchEmission& e);
    // Apply the diagnostic trip bound to whichever back-edge this dispatcher actually emits.
    //
    // This used to live only in the portable back edge, while the arm was announced before the
    // split — so a DIRECT dispatcher printed "bounded" and then emitted an unbounded loop. An
    // announced-but-inert lever is worse than no lever: it invites exactly the reading that the
    // instrument was applied, which is how a null result gets published as evidence.
    uint32_t apply(DispatchEmission& e, uint32_t keep_going) const;
    bool armed() const { return count_var != 0; }

private:
    uint32_t phase = 0, bound = 0;
    uint32_t count_var = 0;
    // The span of DISPATCH ORDINALS the state machine actually visited, tracked only while a bound
    // is armed.
    //
    // `RegisterVariables::pc` holds a dispatcher switch-case ordinal (`dispatch_for_block`), NOT a guest pc — read
    // the store sites, not the variable's name. One ordinal at the instant the cap ran out is a
    // single sample and cannot separate "spinning here" from "passing through here"; the extremes
    // can, because a state machine confined to a few ordinals is cycling among them.
    //
    // Ordinals are only meaningful against the map this phase announces, which is why that map
    // is printed rather than left to be reconstructed by hand. Hand-mapping one of these numbers onto
    // a guest pc range is precisely what produced a wrong published conclusion — instrument trap 172.
    uint32_t min_var = 0, max_var = 0;
};

}   // namespace prosper::gpu::dispatcher
