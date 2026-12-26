// body_route.cpp -- chooses between the dispatcher, straight-line and structured emission.
#include "gpu/recompiler/diagnostics_enabled.hpp"
#include "gpu/recompiler/rdna2_dpp_row_ror8.hpp"
#include "gpu/recompiler/rdna2_readlane_route.hpp"
#include "gpu/recompiler/structured/body_shape.hpp"
#include "gpu/recompiler/structured/regions.hpp"

#include <algorithm>
#include <cstdio>

namespace prosper::gpu::structured {
namespace {

RouteResult emitted_or_refused(bool emitted) {
    return emitted ? RouteResult::Emitted : RouteResult::Refused;
}

// Attempting the dispatcher is only recoverable while it has emitted NOTHING.
// emit_cfg_state_machine writes the dispatcher loop's OpLoopMerge, its OpSelectionMerge and
// the OpSwitch into b.code *before* it emits the per-case block bodies, and it can still
// reject inside a case body (an unlowerable instruction, an unresolvable successor). Falling
// through to the structurizer after that leaves the half-written construct in the module: the
// switch and both merges survive, referencing case / default / continue / merge labels that
// are never emitted. That is structurally invalid SPIR-V, and nothing downstream catches it —
// `spirv-val` is a CI gate over representative modules, not over game shaders, so the module
// reaches the driver, `spirv_to_nir` returns NULL, and RADV dereferences that NULL (#2396).
// So the attempt is transactional: fall back only when the buffer is untouched, and reject
// loudly once anything has been written.
RouteResult try_dispatcher(SpirvCompute& b, RegState& rs, const BodyRequest& q) {
    const size_t checkpoint = b.code.size();
    if (dispatch_body(b, rs, q)) return RouteResult::Emitted;
    if (b.code.size() == checkpoint) return RouteResult::NotTaken;
    if (diagnostics_enabled())
        std::fprintf(stderr,
                     "[cfg-dispatcher-partial] rejected after emitting %zu words; failing the "
                     "shader instead of shipping a half-written dispatcher\n",
                     b.code.size() - checkpoint);
    return RouteResult::Refused;
}

// A compute branch that needs the verdict of the complete guest wave.
//
// Native Vulkan subgroup widths may be 8/16/32 while the guest wave is 32/64. A native
// subgroupAny would let different pieces of one guest wave take different scalar edges.
// The dispatcher performs the reduction through Workgroup scratch and synchronized common
// phases. Top-level wave branches use the compact structured reduction (structured_compute_wave)
// even without a guest barrier; nested wave branches still need this dispatcher. If a guest barrier
// makes that transformation unsafe, reject rather than silently changing the branch domain.
RouteResult dispatch_exact_wave(SpirvCompute& b, RegState& rs, const BodyRequest& q,
                                const BodyShape& shape) {
    if (shape.dispatch_safe) return emitted_or_refused(dispatch_body(b, rs, q));
    const BarrierPhasedCompute phased = analyze_barrier_phased_compute(q.ins);
    if (phased.found && !phased.guarded)
        return emitted_or_refused(retry_in_barrier_phases(b, rs, q));
    log_recompile_diagnostic(b.diagnostic, "compute-cfg-reject", "terminal",
                             "reason=exact-wave-dispatcher-unsafe guest-barrier=1");
    return RouteResult::Refused;
}

// The generic straight-line/structured emitter can use ROW_ROR only when the backend
// guarantees one exact native guest wave. Otherwise the complete program must enter the
// synchronized dispatcher so every invocation reaches both scratch barriers uniformly.
RouteResult dispatch_portable_row_ror8(SpirvCompute& b, RegState& rs, const BodyRequest& q,
                                       const BodyShape& shape) {
    if (shape.dispatch_safe)
        return emitted_or_refused(try_dispatcher(b, rs, q) == RouteResult::Emitted);
    log_recompile_diagnostic(b.diagnostic, "compute-cfg-reject", "terminal",
                             "reason=portable-dpp-row-ror8-dispatcher-unsafe guest-barrier=1");
    return RouteResult::Refused;
}

RouteResult dispatch_portable_readlane(SpirvCompute& b, RegState& rs, const BodyRequest& q,
                                       const BodyShape& shape) {
    if (shape.dispatch_safe)
        return emitted_or_refused(try_dispatcher(b, rs, q) == RouteResult::Emitted);
    if (!q.initial_dispatch_active && !q.force_barrier_phases &&
        can_retry_readlane_barrier_phases(q.ins, rs))
        return emitted_or_refused(retry_in_barrier_phases(b, rs, q));
    log_recompile_diagnostic(b.diagnostic, "compute-cfg-reject", "terminal",
                             "reason=portable-readlane-dispatcher-unsafe guest-barrier=1");
    return RouteResult::Refused;
}

// The same complex compute CFG, blocked from the dispatcher ONLY by guest barriers (#2952).
// `complex_compute` requires `dispatch_safe`, and any S_BARRIER clears that, because
// the whole-stream dispatcher cannot place an OpControlBarrier inside one switch case. The
// exact-wave arm above already answers that case with barrier phases: when no guest branch
// crosses a barrier, each barrier-free phase is its own complete region, compiled by the
// dispatcher, with the barrier emitted once between phases by the outer shell. That arm is
// entered only through a recognised ForwardIf, though, and a kernel whose FIRST branch is an
// EXEC-narrowing loop (`v_cmpx; s_cbranch_execz exit; ...; s_branch head`) makes
// detect_forward_ifs decline on `backward else` before any ForwardIf exists -- and when that
// loop's body writes LDS, detect_divergent_loops' per-invocation model refuses it too. So the
// program had no route at all and reached the straight-line emitter, which rejected the first
// branch (`mode=unresolved-operand` at the s_cbranch_execz).
//
// Observed: Metaphor: ReFantazio's program 0x2281c74100, which composites the 2844x1600 world
// image into the 4K UI target; three phases around two barriers, LDS-filling EXEC loops in
// the first two. The phased path is the existing, reviewed one (analyze_barrier_phased_compute
// proves the split; emit_body's phase shell emits the barriers). This only widens which shapes
// may enter it: complex (more than two branches), barrier-blocked, unguarded, and only once
// the structurizer has DECLINED the stream (cf_rejected). `Ls.empty()` alone was tried and is
// too wide: it also diverts barrier kernels the straight-line path already compiles, which
// changed the multi-wave barrier policy measured by test_rdna2_to_spirv. A guarded phase set
// is already taken at emit_body's entry. Transactional like try_dispatcher: a clean
// decline leaves the stream to the paths below.
// CONFIDENCE: HIGH that the phase split is sound (it is the proof the exact-wave arm relies
// on); MED on scope -- every shape this admits was previously rejected outright, so the
// change can only add compiled programs, never re-route one that already compiled.
RouteResult try_unstructured_barrier_phases(SpirvCompute& b, RegState& rs, const BodyRequest& q,
                                            const BodyShape& shape) {
    if (!b.is_compute || shape.dispatch_safe || shape.branch_count <= 2 ||
        !shape.detector_refused || q.force_barrier_phases || q.initial_dispatch_active != 0)
        return RouteResult::NotTaken;
    const BarrierPhasedCompute phased = analyze_barrier_phased_compute(q.ins);
    if (!phased.found || phased.guarded) return RouteResult::NotTaken;
    const size_t checkpoint = b.code.size();
    if (retry_in_barrier_phases(b, rs, q)) return RouteResult::Emitted;
    return b.code.size() == checkpoint ? RouteResult::NotTaken : RouteResult::Refused;
}

RouteResult emit_through_dispatcher(SpirvCompute& b, RegState& rs, const BodyRequest& q,
                                    const BodyShape& shape) {
    if (!q.allow_cfg_dispatcher) return RouteResult::NotTaken;
    if (shape.exact_compute_wave && !shape.structured_compute_wave)
        return dispatch_exact_wave(b, rs, q, shape);
    const bool portable = b.is_compute && !b.native_subgroup_size;
    if (portable && std::ranges::any_of(q.ins, [](const Rdna2Inst& in) {
            return dpp_row_ror8_op(in) != DppRowRor8Op::None;
        }))
        return dispatch_portable_row_ror8(b, rs, q, shape);
    if (portable && (!shape.branches.empty() || !shape.loops.empty()) &&
        has_ordinary_cfg_readlane(q.ins))
        return dispatch_portable_readlane(b, rs, q, shape);
    if (shape.complex_compute && (shape.detector_refused || shape.loops.empty())) {
        if (const auto tried = try_dispatcher(b, rs, q); tried != RouteResult::NotTaken)
            return tried;
    }
    if (const auto phased = try_unstructured_barrier_phases(b, rs, q, shape);
        phased != RouteResult::NotTaken)
        return phased;
    // In graphics, the SPIR-V invocation already represents one guest lane. Complex reducible
    // control flow therefore needs no workgroup vote: the dispatcher selects the next block from
    // this pixel/vertex's SCC, VCC, or EXEC bit. Keep ordinary structured shaders on their compact
    // SSA path and use the Function-variable fallback only after the narrow structurizer rejects.
    // Only one of these two blocks can run: complex_compute requires b.is_compute and
    // complex_graphics requires graphics (b.is_fragment || b.is_vertex), and a module is
    // one or the other. That exclusivity is what makes a clean reject (0) from the compute block
    // safe to fall through — it reaches this block only in a stage that cannot enter it. If the
    // stage predicates above ever stop being disjoint, this second attempt would run against
    // builder state the first had already touched, and the checkpoint would no longer describe an
    // untouched buffer.
    if (b.structured_body_failed)   // the structured body has had its turn
        return emitted_or_refused(shape.complex_graphics &&
                                  try_dispatcher(b, rs, q) == RouteResult::Emitted);
    if (shape.complex_graphics && shape.detector_refused) return try_dispatcher(b, rs, q);
    return RouteResult::NotTaken;
}

}   // namespace

bool emit_general_body(RangeEmitter& walk, const ir::cfg::StatePlacement& placement,
                       const ir::cfg::RegionPolicy& loop_policy) {
    BodyShape shape = describe_body(walk.b, walk.q);
    report_body_shape(walk.b, walk.q, shape);
    if (const auto dispatched = emit_through_dispatcher(walk.b, walk.rs, walk.q, shape);
        dispatched != RouteResult::NotTaken)
        return dispatched == RouteResult::Emitted;
    if (shape.detector_refused)
        shape.loops
            .clear();   // unmodeled CF somewhere: fall through to straight-line (loud reject)
    if (shape.branches.empty() && shape.loops.empty()) {
        // Straight-line: barriers are wave-uniform, so cross-lane mbcnt is safe here.
        walk.wave_ok = true;
        return walk.emit(0, UINT32_MAX);
    }
    find_fragment_mask_seeds(walk, shape.loops);
    RegionEmitter regions(walk, placement, shape.branches, shape.loops, loop_policy,
                          shape.detector_refused, shape.structured_compute_wave);
    return regions.emit_program();
}

}   // namespace prosper::gpu::structured
