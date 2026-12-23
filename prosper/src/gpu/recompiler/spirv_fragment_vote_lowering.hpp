#pragma once
#include "diagnostics/perf/fragment_vote_diagnostic.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prosper::gpu {

enum class FragmentWavePolicy { Strict, ProvenVotes };

struct FragmentVoteLowering {
    // Owned effective module; empty on refusal. The captured/source module is never modified.
    std::vector<uint32_t> words;
    FragmentVoteRefusal refusal = FragmentVoteRefusal::MalformedModule;
    uint32_t uniform_votes = 0;
    uint32_t dead_votes = 0;
    uint32_t neutral_votes = 0;
    uint32_t lane_votes = 0; // Any(P) replaced by the lane's own varying P
    FragmentVoteFailureDetails failed_vote;

    FragmentVoteLoweringDiagnostic diagnostic() const { return {true, refusal, failed_vote}; }
};

// Input must be a valid guest-generated SPIR-V module, not an unrestricted Vulkan peephole or
// a replacement for spirv-val. Each Any needs an independent certificate: a predicate defined
// uniformly across the intended logical guest wave (including helpers), a finite known-pure SSA
// user graph with no control/effect consumer (a Phi is a pure user), or the neutral selection
// described below. This is NOT a claim that a
// per-draw value is uniform across an arbitrary host Vulkan subgroup: fragment subgroups may mix
// commands. The guest's complete-wave scalar EXEC/VCC test is the semantic target; its Any emission
// is an implementation of that target, not unrestricted source-SPIR-V optimization authority.
// A common-entry one-arm selection additionally permits TRUE control only after proving every
// extra operation UB-free and every live merge export stable and unchanged under P=false. P stays
// varying; an output-dead branch/loop alone is NOT that certificate. A selection whose live merge
// values are the same on every path for a lane with P false may instead follow the lane's own P
// (`prove_fragment_lane_selections`), which runs no region for a lane the guest had masked off on
// its TRUE side. Only that certificate admits buffer and image reads (image size queries
// among them) in a region, and only where no lane runs a read the guest would have skipped (ADR 0039). For an s_cbranch_execz skip
// (ADR 0028) the recompiler's `Prosper.FragmentExecSkipVote=<vote id>` metadata states that the
// GUEST region has no scalar/memory/wave-level/exit effect; with it, an export is also certified
// when its executed value is the same value as its skipped one under P=false. The metadata never
// admits a vote by itself. Strict replay never calls
// this transformation. A caller may certify buffer inputs immutable only after proving that all
// shaders in the pass leave them read-only. Buffer-derived predicates additionally require an
// enabled deterministic robust2 storage-read contract (32-bit aligned range, no rounded padding).
// Only the guest's single runtime-array word-buffer layout is certified; ordinary robust access,
// fixed-array/UBO/push-constant address guesses are not range/definedness authority.
// Word indexes require a non-wrapping stride4 range proof; Float32 word loads require the entry
// point's SignedZeroInfNanPreserve contract, and floating comparisons also require DenormPreserve,
// unless one side is a finite normal constant and both sides are exact transports of Int32 words:
// flushing a subnormal cannot change that relation. An order relation between such a word and zero is
// certified by restating it in the effective module (spirv_fragment_zero_relation.hpp), for all its
// readers. It then gives the flushed answer even for a guest that keeps subnormal inputs; the source
// module does not say which the guest does, and the original relation left it to the device.
// The one float-to-integer route is the recompiler's saturating conversion, matched as a whole
// (spirv_fragment_guarded_conversion.hpp).
// Raw-bit predicates use integer loads; float-to-bits casts do not certify uniformity (sNaN
// quieting is permitted). External writes/atomics/opaque calls retain their rendezvous obligation.
// Initialized scalar Boolean/Int32 recurrences additionally require a closed, grounded proof of
// every branch/switch selector from which a vote still under proof can be reached. Equal values
// at matching visits do not imply equal values across iterations or bounded addresses; recurrence
// facts never expand load admission.
FragmentVoteLowering lower_fragment_votes(const std::vector<uint32_t>& source,
                                         bool immutable_storage_inputs = false,
                                         bool deterministic_storage_reads = false);

} // namespace prosper::gpu
