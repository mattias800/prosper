// body_shape.cpp -- loop admission for compute, and the predicates the route choice reads.
#include "gpu/recompiler/structured/body_shape.hpp"
#include "gpu/recompiler/diagnostics_enabled.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_loop_exec_widening.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>

namespace prosper::gpu::structured {
namespace {

bool has_stable_post_barrier_lds_reads(const std::vector<Rdna2Inst>& ins,
                                       const BarrierPhasedCompute& phased, const DivLoop& loop) {
    // The structured emitter performs the Workgroup load before predicating the VGPR
    // result. Limit this exception to a top-tested EXEC loop, where the body entry
    // proves this invocation active, and keep that proof live through every DS read.
    if (!phased.found || loop.condition != DivLoop::Condition::Exec || loop.bottom_tested)
        return false;
    size_t phase_begin = ins.size();
    size_t phase_end = phased.end_index;
    for (size_t barrier : phased.barriers) {
        if (ins[barrier].pc < loop.header_pc) {
            phase_begin = barrier + 1;
            continue;
        }
        phase_end = barrier;
        break;
    }
    if (phase_begin == ins.size() || (phase_end < ins.size() && loop.exit_pc > ins[phase_end].pc))
        return false;
    // This narrow exception is read-only for the COMPLETE phase. A preceding proved
    // top-level barrier publishes earlier LDS initialization; with no later LDS write,
    // atomic, GDS access, or other DS opcode, each per-lane loop may repeat its own
    // ordinary DS_READ_B32 without introducing visibility or synchronization edges.
    for (size_t i = phase_begin; i < phase_end; ++i)
        if (ins[i].fmt == Rdna2Format::DS && (ins[i].opcode != 0x36 || ins[i].ds_gds)) return false;
    for (const auto& read : ins) {
        if (read.pc < loop.header_pc || read.pc >= loop.backedge_pc || read.fmt != Rdna2Format::DS)
            continue;
        // The condition region runs before the top-of-loop EXEC test. A load there has
        // no active-lane proof yet, so the emitter's unconditional Workgroup access is
        // not safe even though the rest of the phase is read-only.
        if (read.pc <= loop.exit_branch_pc) return false;
        for (const auto& prior : ins) {
            if (prior.pc <= loop.exit_branch_pc || prior.pc >= read.pc) continue;
            if (rdna2_instruction_may_change_exec(prior)) return false;
        }
    }
    return true;
}

// Observation only: the later loop-contract check rejects unsafe scalar live-out.
// This optional trace inventories the scalar reads without granting any authority.
void report_loop_live_outs(const std::vector<Rdna2Inst>& ins, const DivLoop& L) {
    std::set<int> lv, lsr;
    loop_written_regs(ins, L.header_pc, L.backedge_pc, lv, lsr);
    for (const auto& in : ins) {
        if (in.is_end) break;
        if (in.pc < L.exit_pc) continue;
        for (uint32_t oi = 0; oi < in.n_src; ++oi)
            if (in.src[oi].kind == OperandKind::SGPR && lsr.count((int)in.src[oi].value))
                fprintf(stderr,
                        "[compute-exec-loop] post-loop read of loop-advanced s%u at pc=%u "
                        "(per-invocation value; wave max-trip on hardware)\n",
                        (unsigned)in.src[oi].value, in.pc);
    }
}

// Compute VCC-exit loops (#590, extending #615): the fragment-stage uniformity proof is
// data-provenance-based, not stage-based — vcc_exit_is_wave_uniform accepts a compare only
// when every input is scalar/inline/literal or a VGPR whose nearest definition is an
// unmodified uniform VOP1 move from a scalar. With that proven, every lane's compare bool
// is identical, so the wave-empty vccz exit lowers to THIS invocation's !cond exactly as
// in the fragment shell (tid-derived/varying inputs fail the proof and keep rejecting).
// One compute-specific guard (see the per-condition detail below for why both Vcc- and
// Exec-condition loops are safe here — the Exec case is GTA V's exec_cs_2042d47600 grid-stride
// decode loop, #1183):
//   * the body must be barrier/LDS/cross-lane-free — the proof is per-WAVE, and a barrier
//     inside a loop whose trip count could differ across the workgroup's waves would be
//     workgroup-divergent control flow (UB). DOLL's blocked light/fill kernels are
//     straight-line bodies, so nothing observed is lost. CONFIDENCE: MED-HIGH (shared
//     emit machinery; spirv-val + coverage tests + Messenger guard gate it).
// SCC-condition loops use exact architectural scalar control and may retain ordinary
// LDS effects; their synchronized/cross-lane operations remain rejected below.
// Condition::Vcc loops are accepted under the detector's uniformity proof (#615/#590).
// Condition::Exec loops (#590 — DOLL's nested post-process kernel is the observed compute
// case) lower with the per-invocation model: this invocation
// iterates while ITS EXEC bit holds after the header's v_cmpx recompute. Both flavors
// require the barrier/LDS/cross-lane-free body below — the per-invocation trip count can
// differ across a workgroup, so a barrier inside the loop would be workgroup-divergent
// control flow (UB); barriers AFTER the loop are fine (the loop merge reconverges).
bool compute_loops_admitted(const std::vector<Rdna2Inst>& ins, const std::vector<DivLoop>& loops) {
    bool compute_ok = !loops.empty();
    const BarrierPhasedCompute phased = analyze_barrier_phased_compute(ins);
    for (const auto& L : loops) {
        if (!compute_ok) break;
        if (phased.found && L.condition == DivLoop::Condition::Exec)
            compute_ok = loop_widening_exec_pc(ins, L) < 0;
        if (!compute_ok) break;
        const bool stable_post_barrier_reads = has_stable_post_barrier_lds_reads(ins, phased, L);
        for (const auto& in : ins) {
            if (in.is_end || in.pc >= L.exit_pc) break;
            if (in.pc < L.header_pc) continue;
            const bool ds_wave_collective =
                in.fmt == Rdna2Format::DS &&
                (in.opcode == 0x35 || in.opcode == 0x3d || in.opcode == 0x3e ||
                 ds_opcode_is_lane_permute(in.opcode));
            // SCC is architectural scalar control, so an SCC loop executes ordinary LDS
            // effects uniformly within each guest wave just like the existing CountedLoop
            // path. EXEC/VCC loops retain their per-invocation approximation: only ordinary
            // read-only LDS in the proved stable post-barrier phase above is safe. Cross-lane
            // DS collectives, writes/atomics, MBCNT, and a guest barrier remain unavailable.
            const bool stable_lds_read = stable_post_barrier_reads && in.fmt == Rdna2Format::DS &&
                                         in.opcode == 0x36 && !in.ds_gds;
            if ((in.fmt == Rdna2Format::DS &&
                 ((L.condition != DivLoop::Condition::Scc && !stable_lds_read) ||
                  ds_wave_collective)) ||
                (in.fmt == Rdna2Format::SOPP && in.opcode == 0x0a) ||
                (in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x365 || in.opcode == 0x366))) {
                compute_ok = false;
                break;
            }
        }
        if (compute_ok && L.condition == DivLoop::Condition::Exec && diagnostics_enabled())
            report_loop_live_outs(ins, L);
    }
    return compute_ok;
}

void report_denied_wave_route(const SpirvCompute& b, const BodyRequest& q, const BodyShape& shape) {
    // PROSPER_DBG: name WHICH conjunct denied structured wave emission, and what that
    // actually costs THIS stream.
    //
    // When `exact_compute_wave` holds and this conjunction does not, the stream loses
    // structured wave emission. What happens instead is NOT one outcome, and an earlier revision
    // of this reporter asserted the loop-emulating one unconditionally. That was wrong in a way
    // worth recording, because the wrong case is not a corner:
    //
    //   `barriers_are_top_level == false` requires a barrier inside a ForwardIf/DivLoop region.
    //   Any barrier before `is_end` also clears `dispatch_safe`, so the gate below always
    //   takes its `!dispatch_safe` arm -- and `analyze_barrier_phased_compute` marks a
    //   branch that crosses a barrier invalid, so the phased retry does not fire either and the
    //   shader is REJECTED OUTRIGHT. A line claiming "emulates loops" would then describe loop
    //   emulation for a program that emitted no SPIR-V at all.
    //
    // The census that accompanied that revision could not have caught it: the conjuncts it
    // measured were the two that leave `dispatch_safe` alone, so every sampled line landed
    // in the one arm where the sentence happened to be true. A control drawn from the arm that
    // works cannot test the arm that does not.
    //
    // So the outcome is computed rather than assumed, and it is in the KEY as well as the
    // message. `emit_body` reaches this point for one program address from the whole stream, the
    // counted-loop prelude (dispatcher deliberately withheld), the post-loop suffix and per-phase
    // sub-streams; keying on (program, conjunct) alone lets whichever ran first suppress the
    // rest, so the line with the wrong consequence would win. That is the same shared-key
    // suppression fixed on `divloop_reject` (#2684) and not inherited here until review.
    //
    // The neighbouring `[compute-cfg]` line prints `structured_wave=` as a single bool, which
    // cannot name a conjunct at all.
    if (b.is_compute && shape.exact_compute_wave && !shape.structured_compute_wave &&
        recompile_diagnostic_verbose(b.diagnostic.program_address) &&
        b.diagnostic.program_address != 0) {
        const char* outcome =
            !q.allow_cfg_dispatcher
                ? "dispatcher withheld for this sub-stream; emission continues here"
                : (!shape.dispatch_safe
                       ? "dispatcher unsafe (guest barrier): phased retry, else the whole "
                         "program is rejected and emits nothing"
                       : "stream goes to the CFG dispatcher, which emulates loops");
        const std::pair<const char*, bool> conjuncts[] = {
            {"cf-rejected", !shape.detector_refused},
            {"barrier-not-top-level", shape.barriers_are_top_level},
            {"cross-lane-mbcnt", !shape.has_cross_lane_mbcnt},
            {"nested-wave-forward-if", shape.wave_ifs_allowed},
        };
        static std::mutex swr_mu;
        static std::set<std::tuple<uint64_t, std::string, std::string>> swr_seen;
        std::lock_guard<std::mutex> lk(swr_mu);
        // Clearing, not refusing: past the cap the reporter degrades into REPEATING lines rather
        // than dropping them. For a diagnostic, losing tidiness beats losing findings.
        if (swr_seen.size() >= 4096u) swr_seen.clear();
        for (const auto& c : conjuncts) {
            // EVERY false conjunct is named, not just the first. They are independent, so
            // fixing the first one reported can leave the decision unchanged -- a report that
            // stopped at one would send a reader to widen a guard that changes nothing.
            if (c.second) continue;
            if (!swr_seen.emplace(b.diagnostic.program_address, c.first, outcome).second) continue;
            std::fprintf(stderr, "[structured-wave-reject] program=0x%llx %s (%s)\n",
                         (unsigned long long)b.diagnostic.program_address, c.first, outcome);
        }
    }
}

}   // namespace

BodyShape describe_body(const SpirvCompute& b, const BodyRequest& q) {
    const auto& ins = q.ins;
    BodyShape shape;
    // EXEC/VCC/SCC-exit loops (#273/#615/#1554) and structured scalar IFs: SPIR-V loops with
    // header phis. Fragment conditions are wave64 votes; vertex and guarded compute per lane.
    shape.loops = detect_divergent_loops(ins, q.safe, b.is_fragment, b.diagnostic);
    if (b.is_compute && !compute_loops_admitted(ins, shape.loops))
        shape.loops.clear();   // the branch reaches emit_alu -> loud reject
    shape.detector_refused = false;
    shape.branches =
        detect_forward_ifs(ins, /*allow_vcc*/ !b.is_compute, q.code, q.dwords, &q.safe,
                           shape.loops.empty() ? nullptr : &shape.loops, &shape.detector_refused,
                           /*compute_wave_branches*/ b.is_compute, b.diagnostic);

    // UE4's volume-lighting kernels combine nested EXEC loops with a backward VCC vote loop.
    // That shape is intentionally outside the narrow pattern structurizer above. Use the
    // dispatcher fallback only when there is unmistakably complex compute control flow and the
    // body is free of operations whose workgroup-uniform placement the dispatcher cannot prove.
    // Raw DS operations are wave-local memory effects and are valid in a case. Guest barriers
    // remain unsupported; MBCNT is hoisted into the dispatcher's uniform synchronized phase.
    // Existing straight-line, single-if, and recognized single-loop shaders keep their old path.
    shape.branch_count = 0;
    const bool graphics = b.is_fragment || b.is_vertex;
    shape.dispatch_safe = b.is_compute || graphics;
    for (const auto& in : ins) {
        if (in.is_end) break;
        if (in.fmt == Rdna2Format::SOPP && in.opcode == 0x0a) shape.dispatch_safe = false;
        if (in.fmt == Rdna2Format::SOPP && in.opcode >= 0x02 && in.opcode <= 0x09 &&
            in.opcode != 0x03) {
            ++shape.branch_count;
            if (branch_target(in) <= in.pc) shape.has_backedge = true;
        }
    }
    // A lone exit + back-edge is the ordinary single-loop shape. Keep rejecting it when its
    // wave-uniformity proof fails; the dispatcher is reserved for genuinely nested/multi-branch CFGs.
    // The fallback is equally valid for an acyclic branch tree: Astro Bot's screen-space kernels
    // contain several nested forward EXEC/SCC early-outs but no back-edge. Requiring a back-edge
    // left those valid CFGs in the straight-line path, where their first branch rejected.
    shape.complex_compute = b.is_compute && shape.dispatch_safe && shape.branch_count > 2;
    shape.complex_graphics = graphics && shape.dispatch_safe && shape.branch_count > 2;
    shape.exact_compute_wave =
        b.is_compute &&
        std::any_of(shape.branches.begin(), shape.branches.end(),
                    [](const ForwardIf& branch) { return branch.on_exec || branch.on_vcc; });
    // A structured shader may contain top-level guest-wave branches and workgroup-uniform barriers
    // between those regions (DOLL's title grading kernel and UE4's barrier-separated reductions).
    // The generic CFG dispatcher cannot contain guest barriers, but routing the entire shader there
    // is unnecessary: reduce each top-level branch with exact 32/64-lane scratch votes and retain the
    // structured emitter. Loops are not required; a sequence of forward top-level reductions has the
    // same safety argument. Neither a vote nor a guest barrier may be nested in a varying region.
    auto top_level_pc = [&](uint32_t pc) {
        for (const auto& parent : shape.branches) {
            // A proved workgroup-uniform region is entered or skipped by EVERY invocation of the
            // workgroup together (#1554), so it does not make a nested barrier or scratch vote
            // divergent. Only genuinely per-wave regions hide their contents from this test.
            if (parent.uniform_workgroup) continue;
            const uint32_t parent_end = parent.has_else ? parent.merge_pc : parent.target_pc;
            if (parent.branch_pc < pc && pc < parent_end) return false;
        }
        for (const auto& loop : shape.loops)
            if (pc >= loop.header_pc && pc <= loop.backedge_pc) return false;
        return true;
    };
    // An exact native subgroup is the guest wave: whole waves take a branch, on the host as on the
    // console, and the barrier inside stands where the guest's does. A wave that goes past it is
    // the guest program's own affair, and compilers allow a barrier only where all waves agree.
    // A loop keeps the rule: its lanes may leave one at a time.
    // CONFIDENCE: HIGH -- ISA 70648 4.3 (S_BARRIER waits for the waves still running).
    const auto whole_waves_reach = [&](uint32_t pc) {
        return b.native_subgroup_size == b.wave_size && !shape.detector_refused &&
               std::ranges::none_of(shape.loops, [&](const DivLoop& loop) {
                   return pc >= loop.header_pc && pc <= loop.backedge_pc;
               });
    };
    shape.barriers_are_top_level = std::all_of(ins.begin(), ins.end(), [&](const Rdna2Inst& in) {
        return in.fmt != Rdna2Format::SOPP || in.opcode != 0x0a || top_level_pc(in.pc) ||
               whole_waves_reach(in.pc);
    });
    shape.has_cross_lane_mbcnt = std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
        return in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x365 || in.opcode == 0x366) &&
               !(in.src[0].kind == OperandKind::InlineInt && in.src[0].value == -1);
    });
    shape.wave_ifs_allowed =
        std::all_of(shape.branches.begin(), shape.branches.end(), [&](const ForwardIf& branch) {
            // An exact native guest-size subgroup performs the vote without synthesized
            // workgroup barriers, so nested wave branches are safe. Portable scratch votes
            // must remain top-level so every workgroup invocation reaches their barriers.
            return (!branch.on_exec && !branch.on_vcc) || b.native_subgroup_size ||
                   top_level_pc(branch.branch_pc);
        });
    shape.structured_compute_wave = shape.exact_compute_wave && !shape.detector_refused &&
                                    shape.barriers_are_top_level && !shape.has_cross_lane_mbcnt &&
                                    shape.wave_ifs_allowed;
    return shape;
}

void report_body_shape(const SpirvCompute& b, const BodyRequest& q, const BodyShape& shape) {
    report_denied_wave_route(b, q, shape);
    const bool graphics = b.is_fragment || b.is_vertex;
    if (b.is_compute && shape.branch_count &&
        recompile_diagnostic_verbose(b.diagnostic.program_address))
        std::fprintf(stderr,
                     "[compute-cfg] branches=%zu backedge=%d dispatch_safe=%d complex=%d "
                     "structured_ifs=%zu loops=%zu cf_rejected=%d exact_wave=%d "
                     "structured_wave=%d local=%u wave=%u\n",
                     shape.branch_count, shape.has_backedge, shape.dispatch_safe,
                     shape.complex_compute, shape.branches.size(), shape.loops.size(),
                     shape.detector_refused, shape.exact_compute_wave,
                     shape.structured_compute_wave, b.local_count, b.wave_size);
    if (graphics && shape.branch_count &&
        recompile_diagnostic_verbose(b.diagnostic.program_address))
        std::fprintf(stderr,
                     "[graphics-cfg] stage=%s branches=%zu backedge=%d complex=%d "
                     "structured_ifs=%zu loops=%zu cf_rejected=%d\n",
                     b.is_fragment ? "fragment" : "vertex", shape.branch_count, shape.has_backedge,
                     shape.complex_graphics, shape.branches.size(), shape.loops.size(),
                     shape.detector_refused);
}

}   // namespace prosper::gpu::structured
