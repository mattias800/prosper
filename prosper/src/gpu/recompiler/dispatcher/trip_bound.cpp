// trip_bound.cpp -- the diagnostic cap on dispatcher iterations, and its witness.
#include "gpu/recompiler/dispatcher/trip_bound.hpp"

#include "gpu/recompiler/dispatcher/dispatch_emission.hpp"
#include "gpu/recompiler/rdna2_cfg_trip_bound.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>

namespace prosper::gpu::dispatcher {
namespace {

// Publish the ordinal -> guest pc map for this phase, once, when a bound arms.
//
// Every number the witness reports is a dispatch ordinal, and an ordinal means nothing on its
// own. Leaving the reader to reconstruct the mapping is not a documentation gap, it is a defect
// in the instrument: an ordinal that happens to fall inside the block COUNT reads as a plausible
// block index, and mapping it by hand onto a guest pc range is exactly how a wrong conclusion got
// published here (instrument trap 172). Emitting the map costs one line per ordinal, once.
void print_dispatch_map(const SpirvCompute& b, const DispatchPlan& plan, uint32_t phase,
                        uint32_t phase_end) {
    const auto& blocks = plan.blocks;
    const auto& groups = plan.groups;
    std::string map;
    char entry[64];
    for (uint32_t dispatch = 0; dispatch < groups.blocks.size(); ++dispatch) {
        if (groups.blocks[dispatch].empty()) continue;
        const uint32_t entry_block = groups.blocks[dispatch].front();
        const uint32_t last_block = groups.blocks[dispatch].back();
        const uint32_t lo = blocks.starts[entry_block];
        // The final ordinal has no following block start to bound it. Use the phase's own end
        // -- one dword past its last decoded instruction -- rather than UINT32_MAX, which is not
        // a pc and made the last map entry unreadable. `len_dwords` is the decoded length, so
        // this is exact for a variable-length ISA rather than assuming one dword.
        const uint32_t hi =
            last_block + 1 < blocks.starts.size() ? blocks.starts[last_block + 1] : phase_end;
        const int written =
            snprintf(entry, sizeof(entry), "%s%u:pc%u..<%u", dispatch ? " " : "", dispatch, lo, hi);
        if (written > 0)
            map.append(entry, static_cast<size_t>(std::min<size_t>(static_cast<size_t>(written),
                                                                   sizeof(entry) - 1)));
    }
    fprintf(stderr, "[cfg-trip-bound] program 0x%llx phase %u dispatch map: %s\n",
            static_cast<unsigned long long>(b.diagnostic.program_address), phase, map.c_str());
}

}   // namespace

void TripBound::declare(DispatchEmission& e) {
    auto& b = e.b;
    const auto& request = e.request;
    const auto& ins = request.ins;
    phase = b.cfg_phase_ordinal++;
    // ONE end-exclusive boundary for this phase, derived once and used by every report below.
    //
    // The two consumers disagreed before: the announcement used `ins.back().pc` (right for a phase
    // closed by the emitter's synthetic terminator, wrong for a real tail, where it drops the final
    // instruction) while the dispatch map used `pc + len_dwords` (right for a real tail, wrong for a
    // synthetic one, where it re-includes a boundary marker that is not guest code). The fixture made
    // them contradict each other in adjacent lines: `phase 0 guest pc 0..<14` above `6:pc14..<15`.
    const uint32_t phase_end =
        ins.empty() ? 0u
                    : (ins.back().synthetic_terminator ? ins.back().pc
                                                       : ins.back().pc + ins.back().len_dwords);
    bound = emitted_loop_trip_bound(b.diagnostic.program_address, phase,
                                    ins.empty() ? 0u : ins.front().pc, phase_end, request.code,
                                    request.dwords);
    count_var = bound ? e.word_var() : 0u;
    if (count_var) b.store_function(count_var, b.uconst(0));
    if (compute_trip_bound_settings().bound) print_dispatch_map(b, e.plan, phase, phase_end);
    min_var = bound ? e.word_var() : 0u;
    max_var = bound ? e.word_var() : 0u;
    if (min_var) b.store_function(min_var, b.uconst(0xffffffffu));
    if (max_var) b.store_function(max_var, b.uconst(0));
}

uint32_t TripBound::apply(DispatchEmission& e, uint32_t keep_going) const {
    auto& b = e.b;
    const auto& vars = e.vars;
    const uint32_t only_ordinal = compute_trip_bound_settings().only_ordinal;
    if (!count_var) return keep_going;
    // Updated on EVERY back-edge traversal, not only on the hit, so the extremes describe the
    // whole run rather than its final instant.
    const uint32_t dispatch_now = b.load_function(b.t_u32, vars.pc);
    // PROSPER_CFG_TRIP_BOUND_ORDINAL=K counts only the traversals about to dispatch ordinal K.
    // Unselected traversals still run -- they simply do not advance the counter -- so a cap
    // aimed at one guest loop leaves every other loop in the same program running to its own
    // natural end. That is what makes a NEGATIVE arm mean something: the loop was capped and the
    // device still died, so this loop is not the runaway.
    const uint32_t counts = only_ordinal == ComputeTripBoundSettings::kAllOrdinals
                                ? 0u
                                : b.ucmp(Op_IEqual, dispatch_now, b.uconst(only_ordinal));
    const uint32_t previous_trip = b.load_function(b.t_u32, count_var);
    const uint32_t incremented = b.ibin(Op_IAdd, previous_trip, b.uconst(1));
    const uint32_t next_trip = counts ? b.sel(counts, incremented, previous_trip) : incremented;
    b.store_function(count_var, next_trip);
    const uint32_t old_min = b.load_function(b.t_u32, min_var);
    b.store_function(min_var,
                     b.sel(b.ucmp(Op_ULessThan, dispatch_now, old_min), dispatch_now, old_min));
    const uint32_t old_max = b.load_function(b.t_u32, max_var);
    b.store_function(max_var,
                     b.sel(b.ucmp(Op_UGreaterThan, dispatch_now, old_max), dispatch_now, old_max));
    const uint32_t under_bound = b.ucmp(Op_ULessThan, next_trip, b.uconst(bound));
    // WITNESS. A cap that is armed but never reached proves nothing, so record the hit where the
    // host can read it: the internal GDS buffer's top five dwords (kComputeTripWitnessDword),
    // which the host prepares before this dispatch and only touches while armed.
    // Predicated on "still nominally running AND the bound just ran out", so a loop that exits
    // normally writes nothing and the ABSENCE of a record is itself an answer.
    const uint32_t hit = b.land(keep_going, b.logical_not(under_bound));
    // THE WITNESS IS COMPUTE-ONLY, AND THE BOUND IS NOT. Only the compute executor binds the
    // internal GDS buffer (kComputeInternalGdsBinding, gpu_executor.cpp) and only the compute
    // host prepares/reads/restores its top dwords. A graphics pipeline binds nothing at that
    // slot, so emitting the witness in a vertex or fragment module declares a descriptor the
    // pipeline layout does not have -- which does not merely lose the record, it can stop the
    // instrumented draw from being created at all. That failure mode is the exact one this
    // instrument exists to prevent: the draw disappears, the device survives, and the run reads
    // as "the bound fixed it" when the bound never executed. So bound the loop in every stage,
    // publish only where a reader exists, and say which case this is (#3193).
    if (b.is_compute) {
        // EVERY field is published with a device-scope atomic, including the two that are
        // invocation-invariant. Concurrent non-atomic stores of the same value are still a data race
        // by the memory model, and "they happen to agree" is not a publication protocol -- it is the
        // same reasoning that made the last-writer range look coherent. Max is idempotent for a flag
        // and for a compile-time constant, so this costs nothing and removes the exception.
        b.compute_gds_atomic_minmax(Op_AtomicUMax, b.uconst(kComputeTripWitnessDword + 0),
                                    b.uconst(1), hit);
        b.compute_gds_atomic_minmax(Op_AtomicUMax, b.uconst(kComputeTripWitnessDword + 1),
                                    b.uconst(phase), hit);
        // Fields 2..4 are per-invocation and must be REDUCED, not overwritten. The deleted field
        // here was the dispatcher ordinal at the instant one invocation hit the cap: a single
        // sample, unusable for the question ("is it cycling?"), and the field whose label was
        // published wrongly twice. The span it belonged to is what actually answers that, so only
        // the span survives -- and as true extremes over every invocation rather than whichever
        // wrote last.
        b.compute_gds_atomic_minmax(Op_AtomicUMax, b.uconst(kComputeTripWitnessDword + 2),
                                    next_trip, hit);
        b.compute_gds_atomic_minmax(Op_AtomicUMin, b.uconst(kComputeTripWitnessDword + 3),
                                    b.load_function(b.t_u32, min_var), hit);
        b.compute_gds_atomic_minmax(Op_AtomicUMax, b.uconst(kComputeTripWitnessDword + 4),
                                    b.load_function(b.t_u32, max_var), hit);
    } else {
        // Announced once per program, not per back-edge, and phrased as what the run CANNOT
        // tell you: without a witness, a surviving device is evidence about the bound only if
        // the draw is independently shown to have still executed (the census counts it).
        static std::mutex graphics_note_mutex;
        static std::set<uint64_t> graphics_noted;
        bool first_note = false;
        {
            std::lock_guard lock(graphics_note_mutex);
            first_note = graphics_noted.insert(b.diagnostic.program_address).second;
        }
        if (first_note)
            fprintf(stderr,
                    "[cfg-trip-bound] program 0x%llx is a GRAPHICS stage: the back edge IS "
                    "bounded, but no witness is emitted (the internal GDS buffer is bound by "
                    "the compute executor only). A surviving device therefore does not by "
                    "itself prove the cap was reached -- confirm the draw still ran, e.g. with "
                    "PROSPER_DRAW_PROGRAM_CENSUS.\n",
                    static_cast<unsigned long long>(b.diagnostic.program_address));
    }
    return b.land(keep_going, under_bound);
}

}   // namespace prosper::gpu::dispatcher
