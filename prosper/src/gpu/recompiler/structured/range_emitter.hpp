#pragma once
// range_emitter.hpp -- the shared walk over one body request's instructions.
#include "gpu/recompiler/structured/body_request.hpp"

#include <map>
#include <set>

namespace prosper::gpu::structured {

// The route units take turns moving `idx` forward: they consume the branches, and emit() lowers what
// lies between them.
struct RangeEmitter {
    SpirvCompute& b;
    RegState& rs;
    const BodyRequest& q;
    // q.safe plus the branches the chosen route proved redundant.
    std::unordered_set<uint32_t> safe;
    size_t idx = 0;
    // Cross-lane wave ops (mbcnt) emit LDS + barriers, which are only valid at wave-uniform points,
    // so they are allowed ONLY in the straight-line path (no divergent loop/if around them).
    bool wave_ok = false;
    // Populated only for the structured fragment-loop path. Seed in the branch-free prefix,
    // after the real scalar definition, so even a branch that skips the loop retains its value.
    std::map<int, uint32_t> fragment_mask_seed_pc;
    std::set<int> promoted_fragment_masks;

    // Emits the instructions whose pc is in [pc_lo, pc_hi).
    bool emit(uint32_t pc_lo, uint32_t pc_hi);
    // Steps over the branch at `pc`, if the walk stands on it.
    void skip_branch(uint32_t pc);
    // The same, after stepping over whatever is still ahead of it.
    void skip_through_branch(uint32_t pc);
    void omit_promoted_scalar_phis(std::set<int>& writes) const;
    // Behind a join: such a mask has no words there, whatever one of the arms left in `rs`.
    void forget_promoted_scalar_words();
    // The value a register contributes to a join.
    uint32_t vget(int reg) const;
    uint32_t sget(int reg) const;

private:
    bool emit_instruction(const Rdna2Inst& in);
    bool promote_fragment_masks(const Rdna2Inst& in);
    bool store_ngg_trace(const Rdna2Inst& in, uint32_t entry_exec);
    void report_unlowered(const Rdna2Inst& in, bool handled) const;
};

}   // namespace prosper::gpu::structured
