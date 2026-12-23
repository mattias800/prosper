// wave64_mask_facts.hpp -- the state and the result of the Wave64 solver. Only plan_facts and the
// solver use it: the rest of the dispatcher reads DispatchTags and DispatchValidity.
#pragma once

#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/dispatcher/guarded_words.hpp"

#include <set>
#include <vector>

namespace prosper::gpu {
class GuestWordValidity;
}

namespace prosper::gpu::dispatcher {

struct Wave64BlockFacts {
    BlockTags tags;
    // Words that hold an entry-M0 token (`s_mov_b32 sN, m0`, #3133) on every path, i.e. a definite
    // NON-mask definition that carries no value. It is deliberately NOT a scalar word: `load_state`
    // would then reload the Function variable's zero placeholder as data (the silent fabrication
    // #3308/#3312 record). Its one consumer is the restore `s_mov_b32 m0, sN`, which the emitter
    // lowers by consuming the token without reading a value, so that read cannot pick up the wrong
    // domain of an ambiguous pair. Any other write of the word ends the fact.
    std::set<int> m0_tokens;
    // Words a V_READLANE may have written last (a MAY fact, joined by union). See
    // PcValidity::scalar_data_writelane.
    std::set<int> readlane_words;
    // Which saved-mask half each spill slot and reloaded SGPR holds (rdna2_spilled_mask_halves),
    // so `s_mov_b64 dst, s[N:N+1]` over both reloaded halves of one mask stays a mask. Tracked only
    // with an exact native Wave64 subgroup, where that move also materializes the ballot words.
    // It also carries the relay marks, which are the validity half of this solver.
    SpilledMaskHalves halves;
    // Nothing has written VCC on any path here: `mask_pairs` holds 106 only because the shell starts
    // with a false VCC. Hardware loads nothing into VCC, so its two words are arbitrary, and a join
    // with a path that wrote data there is data with arbitrary words, not a mask/data conflict.
    bool vcc_unwritten = false;
    // Not computed with a `guest`, which answers for whole values.
    GuardedWords guards;
    bool operator==(const Wave64BlockFacts&) const = default;
};

struct Wave64Solution {
    std::vector<Wave64BlockFacts> in;
    std::vector<bool> reachable;
};

// Fills `solution` and the per-pc parts of the plan's tags and validity. False: refused, and the
// reason is logged. With `guest` it answers what the relay marks in Wave64BlockFacts::halves
// answer otherwise, and those are not computed.
bool solve_wave64_mask_facts(const SpirvCompute& b, const DispatchRequest& request,
                             const RegState& initial, const ServiceRecognizers& recognize,
                             const ComputeDppQuadOrService& quad_or,
                             const PacketRawMasks& packet_raw_masks, DispatchPlan& plan,
                             const GuestWordValidity* guest, Wave64Solution& solution);

}   // namespace prosper::gpu::dispatcher
