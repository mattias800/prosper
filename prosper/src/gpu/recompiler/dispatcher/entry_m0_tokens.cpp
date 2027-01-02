// entry_m0_tokens.cpp -- where a saved, never-written M0 may still sit in an SGPR.
#include "gpu/recompiler/instructions_in.hpp"
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"

namespace prosper::gpu::dispatcher {
namespace {

// #3133: every scalar the stream touches gets a Function variable that is STORED AS ZERO when
// the architectural word has no value on this path, and reloaded as ordinary tracked data at
// each block entry -- the same fabricated zero a CFG phi would invent, one indirection further
// away. An entry-M0 token is precisely a word with no value, so it cannot survive a dispatcher
// edge. There is no MUST analysis for it here (the sibling one, `entry_wave64_scalar_words`,
// exists only on the Wave64 mask path), so take the MAY set -- every register any save in this
// stream can leave holding the token -- and re-establish the TOKEN on those words at every
// block entry, dropping the reloaded placeholder. Erasing alone would not do: an untracked
// ordinary SGPR reads as `uconst(0)` with `ok` left true, so it would fabricate the same word
// silently. With the token, a save and its restore inside one block still work, and anything
// that crosses a dispatcher edge rejects loudly at its read.
//
// This over-rejects a register that the shader reuses for real data in a LATER block, which is
// the price of having no MUST analysis here; it is the safe direction, and it can only cost a
// shader that contains `s_mov_b32 sX, m0`, every one of which rejected outright before #3133.
// The set is empty for every other shader, so nothing that compiles today can change.
std::set<int> may_hold_tokens(const std::vector<Rdna2Inst>& ins) {
    std::set<int> entry_m0_may_hold;
    for (const auto& in : ins) {
        if (in.is_end) break;
        if (in.fmt == Rdna2Format::SOP1 && in.opcode == 0x03 &&
            in.src[0].kind == OperandKind::Special && in.src[0].value == 124 && in.dst.value <= 105)
            entry_m0_may_hold.insert(in.dst.value);
    }
    // Copies carry a token on, also against program order (around a loop).
    for (bool grew = !entry_m0_may_hold.empty(); grew;) {
        grew = false;
        for (const auto& in : ins) {
            if (in.is_end) break;
            if (copies_scalar_word(in) && entry_m0_may_hold.contains(in.src[0].value))
                grew |= entry_m0_may_hold.insert(in.dst.value).second;
        }
    }
    return entry_m0_may_hold;
}

}   // namespace

// #3133's `entry_m0_may_hold` is a WHOLE-STREAM MAY set, and `load_state` stamps it at EVERY
// dispatcher block entry -- the program's own ENTRY block included. Its comment predicted the
// cost as "over-rejects a register that the shader reuses for real data in a LATER block"; the
// entry block is the case where that is not a judgement call but provably wrong. No instruction
// has run there, so no save can have executed, and every scalar still holds the inbound word the
// hardware placed in it.
//
// Stray's compute program `0x300e390000` is the worked example (#3308; the title-screen
// background it belongs to is #3126). It saves M0 into s14 at pc157 and pc274 -- and s14 is ALSO
// the compute stage's workgroup-id X, so `v_lshl_add_u32 v11, s14, 3, v0` at pc4, the shader's
// own global-thread-index computation four dwords into the program, read a token for a save 153
// dwords AHEAD of it and the whole dispatch was skipped. The Plucky Squire's `0x3015ab0000`
// carries the byte-identical defect. Grand Theft Auto V's `lighting.bin` carries the byte-
// identical PATTERN -- it saves into s6/s7 and its pc1 is `v_lshl_add_u32 v5, s6, 6, v0` -- but
// is NOT a demonstrated carrier: it lowers through the straight-line emitter and rejects on an
// earlier MUBUF, so it never reaches `load_state` at all.
//
// Narrow it to an entry-rooted forward MAY dataflow over the same CFG the mask analyses
// walk: GEN on #3133's own save shape, a UNION join, and DELIBERATELY NO KILL. The two bounds
// that makes true are what the transform rests on, and both are unconditional:
//
//   UPPER  entry_m0_in[B] is a subset of `entry_m0_may_hold`, because the only insertion below
//          is GEN and GEN's predicate is the one that builds that set. So this can only REMOVE
//          tokens relative to #3133, and a removed token can never turn an accepted program into
//          a rejected one.
//   LOWER  entry_m0_in[B] contains every register whose token the EMITTER could hold live on
//          entry to B, for saves inside this region. The only site that ORIGINATES a token is a
//          save (`rdna2_emit_alu.cpp:1337`); a copy of a token's register carries it on, and both
//          sets here follow copies (`copies_scalar_word`). `emit_alu:1354` erases one, and
//          `join_entry_m0` (`rdna2_to_spirv_internal.hpp:4957-4964`) both inserts and erases but
//          only PROPAGATES an existing one across a structured join -- it cannot invent a token
//          for a register no save ever wrote. A union over every path from every save is
//          therefore a superset of whatever the emitter can be carrying, whichever path it
//          arrived by.
//
// The LOWER bound is why there is no KILL, and it is not an oversight. Dropping a token that the
// emitter would keep is NOT the safe direction: `load_state` gives every referenced scalar a
// Function-variable value, `save_state` stores ZERO for a written register with no
// `state.sreg` entry, and `operand_bits` consults `rs.sreg` first -- so a dropped token reads
// back as 0 with `ok` still true. That converts a loud reject into a silent fabricated word,
// which is the exact outcome `join_entry_m0` exists to prevent. A KILL would have to fire only
// on writes that provably PUBLISH a scalar value, and the emitter has no such predicate: its
// token survives every value-less write (a VOPC SGPR destination, the B32 mask logical family at
// `rdna2_emit_alu.cpp:1703-1707`, `s_getpc_b64`), staying live and rejecting. Killing on
// `for_each_scalar_write` would fire on all of those. #3133 chose that over-rejection knowingly
// -- "over-rejects rather than fabricates ... left as the safe direction" -- and without a KILL
// this dispatcher path now agrees with the emitter instead of being more permissive than it.
// A precise KILL wants a value-publishing predicate shared with `emit_alu`, so that the two
// cannot drift. For Wave64 that predicate is the MUST set `wave64_scalar_word_in`, applied in
// `load_state` (#4706); Wave32 and the terminal call keep this MAY set unchanged. Where a token
// STARTS agrees too: the analysis's `m0_token_save` needs `!scalar_words.contains(124)`,
// emit_alu's needs `!rs.sreg.contains(124)`, and at each block entry `load_state` makes
// `state.sreg` (words <= 124) equal to the MUST set. Counting a word as data where the emitter
// has none would reload a fabricated zero for ANY register, an invariant the dispatcher already
// rests on; the converse starts a token only in the analysis, so the KILL does not fire and the
// read rejects (the safe side).
//
// BOTH BOUNDS ARE SCOPED TO ONE DISPATCHER REGION, and `emit_body` runs several: a
// barrier-phased compute kernel calls this function once per phase with the SAME `RegState&`
// (`emit_phase` in emit_body). A token can therefore be live on ENTRY to this region, created by a save
// in an earlier phase -- which is why the LOWER bound is not "no save has executed", and why
// block 0 is seeded rather than left empty.
//
// It has to be seeded explicitly because the token does not survive the boundary on its own:
// the previous region ends with `initial = load_state()`, whose `RegState` is
// default-constructed and copies seven named fields from `initial`, `sreg_entry_m0` NOT among
// them -- while the stamp it does apply erases those registers from `initial.sreg`. The next
// region's prologue then stores ZERO into their Function variables (RegisterVariables::initialize), so an
// unseeded block 0 reads the token-bearing register back as 0 with `ok` true. Before this
// narrowing that was covered by accident, because the old whole-stream stamp re-armed the set at
// every block entry of every phase.
//
// The INTERSECTION with `entry_m0_may_hold` is load-bearing, not tidiness: it is what keeps the
// UPPER bound true across the seed, so this can still only remove tokens relative to #3133 and
// can never newly reject a program that compiled before. Its cost is that a register saved in an
// earlier phase and NOT saved again in this one is not re-armed here -- a hole that predates this
// change and that the old code did not cover either, since its own set was per-region too. It is
// #3314. The seed below is UNCOVERED BY TESTS, and `test_entry_m0_dispatcher` records the two
// fixtures that were tried and the named mechanism that blocked each. It also records the shape
// that should work and was not tried: the multi-region path does NOT need a dispatcher nested
// inside a dispatcher. `emit_body` gates it on
// `phased.guarded || initial_dispatch_active || force_barrier_phases`, and the THIRD disjunct is
// set automatically -- an unguarded barrier-phased kernel whose `cfg_dispatch_safe` is false (a
// NESTED WAVE BRANCH) re-enters `emit_body` with `force_barrier_phases=true` and
// `initial_dispatch_active=0`, after which every phase goes to `emit_cfg_state_machine`. That is
// the ordinary route for such a kernel, not an exotic one.
EntryM0Tokens plan_entry_m0_tokens(const std::vector<Rdna2Inst>& ins, const RegState& initial,
                                   const DispatchBlocks& blocks) {
    EntryM0Tokens result;
    result.may_hold = may_hold_tokens(ins);
    for (const int reg : result.may_hold)
        if (entry_m0_live(initial, reg)) result.inherited.insert(reg);

    result.in.resize(blocks.starts.size());
    result.reachable.resize(blocks.starts.size(), false);
    if (!result.may_hold.empty() && !blocks.starts.empty()) {
        // Block 0 is this REGION's entry, as it is for the mask analyses. Its in-set is the
        // inherited set above -- empty for a single-region shader, and for the first phase of a
        // phased one -- and it grows only if a back edge reaches block 0, which is legal and which
        // the union below handles. The guarantee is "no save in THIS region has executed on entry",
        // not "this set is empty"; only the first is true by construction.
        result.in.front() = result.inherited;
        result.reachable.front() = true;
        std::vector<uint32_t> pending{0};
        while (!pending.empty()) {
            const uint32_t block = pending.back();
            pending.pop_back();
            std::set<int> tokens = result.in[block];
            const uint32_t lo = blocks.starts[block];
            const uint32_t hi =
                block + 1 < blocks.starts.size() ? blocks.starts[block + 1] : UINT32_MAX;
            for (const auto& in : instructions_in(ins, lo, hi)) {
                // `is_end` is skipped rather than treated as a terminator, where the whole-stream
                // scan that builds the MAY set stops at the first one. So this walk can GEN from a
                // save past an early `s_endpgm` that the MAY set never saw, which makes the set
                // potentially LARGER, not smaller -- the direction the LOWER bound wants and the one
                // that would break UPPER if the two disagreed. They cannot: a save past an early
                // `s_endpgm` is unreachable, so no `successors` edge leads to its block and the walk
                // never visits it. UPPER therefore holds for the sets that are actually consulted.
                if (in.is_end) continue;
                if (in.fmt == Rdna2Format::SOP1 && in.opcode == 0x03 &&
                    in.src[0].kind == OperandKind::Special && in.src[0].value == 124 &&
                    in.dst.value <= 105)
                    tokens.insert(in.dst.value);
                else if (copies_scalar_word(in) && tokens.contains(in.src[0].value))
                    tokens.insert(in.dst.value);
            }
            for (const uint32_t successor : blocks.successors[block]) {
                if (!result.reachable[successor]) {
                    result.reachable[successor] = true;
                    result.in[successor] = tokens;
                    pending.push_back(successor);
                    continue;
                }
                std::set<int> joined = result.in[successor];
                joined.insert(tokens.begin(), tokens.end());
                if (joined != result.in[successor]) {
                    result.in[successor] = std::move(joined);
                    pending.push_back(successor);
                }
            }
        }
    }
    return result;
}

}   // namespace prosper::gpu::dispatcher
