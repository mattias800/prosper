// counted_loop.cpp -- a program with one counted loop: prelude, loop, postlude.
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include "gpu/recompiler/rdna2_counted_loop_guard.hpp"
#include "gpu/recompiler/rdna2_lane_slot_carry.hpp"
#include "gpu/recompiler/rdna2_loop_vcc_carry.hpp"
#include "gpu/recompiler/structured/routes.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <unordered_map>

namespace prosper::gpu::structured {
namespace {

struct Prelude {
    std::vector<ForwardIf> ifs;
    Rdna2Inst end;   // artificial terminator at the loop header
    bool guarded_narrow_entry = false;
};

// The counted-loop route claims the whole program, but `detect_counted_loop` misses a
// bottom-tested EXEC loop (`s_andn2_b64 exec, exec, vcc; s_cbranch_execnz header`) in the
// prelude. Probe the prelude first: one this route cannot structure falls back to the general
// route below (divergent loops, forward ifs, then the CFG dispatcher), which knows that shape.
RouteResult admit_prelude(RangeEmitter& walk, const CountedLoop& L, Prelude& prelude) {
    const auto& q = walk.q;
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    // Proven wave-empty EXEC guards around or inside the loop (rdna2_counted_loop_guard.cpp).
    prelude.guarded_narrow_entry = mark_counted_loop_exec_guards(ins, L, walk.safe);
    // 1. Pre-loop body. A compiler may place one ordinary uniform if/else before the canonical
    // counted loop (Evergate selects one of two constant blocks this way; Astro's NGG culling
    // prelude also has a one-arm conditional). Structure that choice with the same two-arm PHIs
    // as the general forward-if path, then enter the existing counted-loop lowering. Anything
    // nested/more complex stays unsupported and rejects visibly.
    std::vector<Rdna2Inst> preloop;
    for (const auto& in : ins) {
        if (in.pc >= L.header_pc) break;
        // A forward execz spanning the counted loop is a redundant wave-empty guard when the
        // prelude reaches it with full EXEC. Leave it in the emitted stream (emit_alu proves
        // full EXEC and otherwise rejects), but do not ask the pre-loop uniform-if detector to
        // model a region whose body deliberately extends beyond its artificial end marker.
        if (counted_route_exec_guard(in, L)) continue;
        preloop.push_back(in);
    }
    prelude.end.pc = L.header_pc;
    prelude.end.is_end = true;
    preloop.push_back(prelude.end);
    bool preloop_rejected = false;
    prelude.ifs = detect_forward_ifs(preloop, /*allow_vcc*/ !b.is_compute, q.code, q.dwords,
                                     &walk.safe, nullptr, &preloop_rejected,
                                     /*compute_wave_branches*/ b.is_compute, b.diagnostic);
    // detect_forward_ifs clamps a branch to an immediate s_endpgm at its artificial end marker
    // and records it as early_out. In this truncated prelude that can be a real branch over the
    // entire counted loop, so it cannot be structured as an ordinary one-arm conditional.
    const bool preloop_if_unsupported =
        std::any_of(prelude.ifs.begin(), prelude.ifs.end(), [&](const ForwardIf& branch) {
            return branch.early_out ||
                   (branch.has_else ? branch.merge_pc : branch.target_pc) > L.header_pc;
        });
    if (preloop_if_unsupported) {
        log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                 "counted-loop prelude cfg rejected=%u ifs=%zu header=%u",
                                 preloop_rejected, prelude.ifs.size(), L.header_pc);
        return RouteResult::Refused;
    }
    if (preloop_rejected) {
        // The prelude holds control flow the forward-if scan refuses without loop information
        // (Kena's 0x5006fb0000 carries a bottom-tested EXEC loop before its counted loop). Nothing
        // has been emitted yet, so decline this route instead of refusing the program. Undo the
        // guard marks above: they were proven for THIS route's loop structure, and the general
        // route must start from the caller's linearization set, as it does for any program
        // without a counted loop.
        log_recompile_diagnostic(
            b.diagnostic, "compute-struct-reject", "route-decline",
            "counted-loop prelude cfg rejected header=%u: trying the general route", L.header_pc);
        walk.safe = q.safe;
        return RouteResult::NotTaken;
    }
    return RouteResult::Emitted;
}

// The prelude's single uniform if/else, joined with two-way phis.
bool emit_prelude_choice(RangeEmitter& walk, const CountedLoop& L,
                         const ir::cfg::StatePlacement& placement, const ForwardIf& F) {
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    auto& rs = walk.rs;
    if (!walk.emit(0, F.branch_pc)) return false;
    if (walk.idx >= ins.size() || ins[walk.idx].pc != F.branch_pc) return false;
    ++walk.idx;   // consume the conditional branch
    // The structured PHIs below use zero for an SGPR absent on one predecessor. From this
    // point onward map presence alone is no longer a scalar-lifetime MUST fact.
    rs.scalar_presence_has_no_placeholders = false;
    // An scc-conditioned forward-if with a POISONED SCC (rs.scc == 0: a 64-bit mask op was
    // the last architectural SCC writer, unrepresentable per-lane) must reject — this is
    // exactly the non-adjacent stale-SCC consumer from the ISA audit (#879).
    if (!F.on_exec && !F.on_vcc && !scalar_condition_defined(b, rs, F.branch_pc)) return false;
    if (F.on_vcc && !rs.vcc) return false;
    uint32_t condition = F.on_exec ? rs.exec : (F.on_vcc ? rs.vcc : rs.scc);
    if (b.is_fragment && (F.on_exec || F.on_vcc) &&
        !(F.on_vcc && rs.vcc == rs.vcc_wave_uniform && vcc_exit_is_wave_uniform(ins, F.branch_pc)))
        condition = b.fragment_wave_any(condition);
    condition = F.on_scc0 ? condition : b.logical_not(condition);
    const RegState before = rs;
    std::set<int> written_v, written_s;
    const uint32_t then_end = F.has_else ? F.sb_pc : F.target_pc;
    const uint32_t merge_pc = F.has_else ? F.merge_pc : F.target_pc;
    if_join_regs(ins, F, merge_pc, placement, written_v, written_s);
    const uint32_t then_label = b.id(), else_label = b.id(), merge_label = b.id();
    b.emit_selmerge(merge_label);
    b.emit_condbranch(condition, then_label, else_label);

    b.emit_label(then_label);
    if (!walk.emit(F.branch_pc + 1, then_end)) return false;
    if (F.has_else) {
        if (walk.idx >= ins.size() || ins[walk.idx].pc != F.sb_pc) return false;
        ++walk.idx;   // consume the then arm's jump to the merge
    }
    const uint32_t then_block = b.cur_block;
    const LaneSlotEdge then_slots = LaneSlotEdge::of(rs, then_block);
    std::unordered_map<int, uint32_t> then_v, then_s;
    for (int reg : written_v) then_v[reg] = walk.vget(reg);
    for (int reg : written_s) then_s[reg] = walk.sget(reg);
    // #3133: which of those scalars is the THEN edge holding as an entry-M0 token? `sget`
    // rendered each of them as uconst(0) above; the meet below decides whether that value
    // may be phi'd at all.
    std::set<int> then_entry_m0;
    for (int reg : written_s)
        if (entry_m0_live(rs, reg)) then_entry_m0.insert(reg);
    const MergeEdgeMarks then_marks = merge_edge_marks(rs, written_s);   // #4706
    const uint32_t then_scc = rs.scc, then_vcc = rs.vcc, then_exec = rs.exec;
    const bool then_narrowed = rs.exec_narrowed;
    const auto then_bool = rs.sreg_bool;
    const auto then_bool_b32 = rs.sreg_bool_b32;
    const auto then_written = rs.sreg_written;
    const auto then_ud_alias = rs.sreg_ud_alias;   // the then edge's copy-alias claims
    b.emit_branch(merge_label);

    rs = before;
    b.emit_label(else_label);
    if (F.has_else && !walk.emit(F.target_pc, merge_pc)) return false;
    const uint32_t else_block = b.cur_block;
    b.emit_branch(merge_label);
    b.emit_label(merge_label);
    for (int reg : written_v) {
        const uint32_t else_value = walk.vget(reg);
        if (then_v[reg] != else_value)
            rs.vreg[reg] =
                b.emit_phi_2way(b.t_u32, then_v[reg], then_block, else_value, else_block);
    }
    for (int reg : written_s) {
        const uint32_t else_value = walk.sget(reg);
        join_merge_edge(rs, reg, then_marks);
        // `rs` is the else edge here; skip the phi entirely when the token decides (#3133).
        if (!join_entry_m0(rs, reg, then_entry_m0.count(reg) != 0)) continue;
        if (then_s[reg] != else_value)
            rs.sreg[reg] =
                b.emit_phi_2way(b.t_u32, then_s[reg], then_block, else_value, else_block);
    }
    join_merge_scc_and_slots(rs, then_marks);   // #4706, before SCC becomes the phi
    if (then_scc != rs.scc)
        // A poisoned (0) input degrades to bfalse across the merge — no invalid SPIR-V and
        // no stricter rejection than the pre-poison behavior; straight-line consumers of a
        // poisoned SCC are still rejected at their own sites.
        rs.scc = b.emit_phi_2way(b.t_bool, then_scc ? then_scc : b.bfalse(), then_block,
                                 rs.scc ? rs.scc : b.bfalse(), else_block);
    if (then_vcc != rs.vcc)
        rs.vcc = !then_vcc || !rs.vcc
                     ? 0u
                     : b.emit_phi_2way(b.t_bool, then_vcc, then_block, rs.vcc, else_block);
    if (then_exec != rs.exec)
        rs.exec = b.emit_phi_2way(b.t_bool, then_exec, then_block, rs.exec, else_block);
    join_lane_slots(b, rs, then_slots, LaneSlotEdge::of(rs, else_block), F.branch_pc);
    rs.exec_narrowed = then_narrowed || rs.exec_narrowed;
    rs.sreg_written.insert(then_written.begin(), then_written.end());
    for (int reg : then_written) rs.sreg_input.erase(reg);
    merge_ud_alias(rs, then_ud_alias);   // `rs` holds the else edge here (#1773)
    if (then_bool != rs.sreg_bool || then_bool_b32 != rs.sreg_bool_b32) {
        log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                 "counted-loop prelude changes mask domain");
        return false;   // no mask-domain PHIs in this narrow composition
    }
    return walk.emit(merge_pc, L.header_pc);
}

bool emit_prelude(RangeEmitter& walk, const CountedLoop& L,
                  const ir::cfg::StatePlacement& placement, const Prelude& prelude) {
    const auto& q = walk.q;
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    auto& rs = walk.rs;
    if (prelude.ifs.empty()) {
        if (!walk.emit(0, L.header_pc)) return false;
    } else if (prelude.ifs.size() > 1) {
        // The general structurizer already owns nested and disjoint ForwardIf trees, including
        // exact guest-wave EXEC/VCC tests in compute. Reuse it for a multi-choice prefix instead
        // of duplicating another recursive IF emitter inside the counted-loop path. Keep every
        // real prefix instruction here (including a proven-safe guard spanning the whole loop):
        // the truncated scan above intentionally omitted that guard only so it was not mistaken
        // for an early-out at the artificial end marker. effective_safe still makes emit_alu
        // linearize a proven spanning guard, and inherited dead masks retain whole-shader liveness.
        std::vector<Rdna2Inst> preloop_body;
        for (const auto& in : ins) {
            if (in.pc >= L.header_pc) break;
            preloop_body.push_back(in);
        }
        preloop_body.push_back(prelude.end);
        if (!emit_body(b, rs, preloop_body, walk.safe, q.rt, q.allow_exec_update, q.allow_smem,
                       q.exp_fn, q.code, q.dwords, &q.dead_masks,
                       /*allow_cfg_dispatcher*/ false))
            return false;
        while (walk.idx < ins.size() && ins[walk.idx].pc < L.header_pc) ++walk.idx;
        if (walk.idx >= ins.size() || ins[walk.idx].pc != L.header_pc) return false;
    } else {
        return emit_prelude_choice(walk, L, placement, prelude.ifs[0]);
    }
    return true;
}

bool emit_loop(RangeEmitter& walk, const CountedLoop& L, const ir::cfg::StatePlacement& placement,
               bool guarded_narrow_entry) {
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    auto& rs = walk.rs;
    // Ordinary counted loops require full EXEC at entry. An NGG vertex is already represented by
    // one independent Vulkan invocation, however, so its EXEC bit is an ordinary per-invocation
    // Boolean. Carry that bit through the loop just like SCC/VCC instead of rejecting Astro Bot's
    // fixed-trip culling loop merely because some guest lanes were masked before its header.
    const bool carry_vertex_exec = b.ngg_one_lane && rs.exec_narrowed;
    if (rs.exec_narrowed && !guarded_narrow_entry && !carry_vertex_exec) {
        log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                 "counted-loop enters with narrowed EXEC");
        return false;
    }
    // 2. Loop-carried registers -> a header OpPhi each. `cond_written` = regs written in the CONDITION
    // region [header, exit_branch): those execute on the exiting iteration too, so their post-loop
    // value is the condition-block value (which dominates the merge), NOT the phi (defect A). SCC/VCC
    // always get a phi so any cross-iteration carry is valid SSA (defect C); they're recomputed each
    // iteration in practice, so the phi is usually dead — harmless.
    std::set<int> cv, cs, condv, conds, scalar_may_writes;
    loop_join_regs(ins, L, placement, cv, cs, condv, conds);
    loop_scalar_may_writes(ins, L.header_pc, L.backedge_pc, scalar_may_writes);
    // Both refusals below used to return in silence, so a Wave32 counted loop that recycles a
    // live B32 mask register (VCC_LO after a compare) was refused with no reason at all.
    for (int reg : rs.sreg_bool_b32)
        if (scalar_may_writes.contains(reg)) {
            log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                     "counted-loop body scalar-writes s%d while it holds a live "
                                     "B32 lane mask (header pc=%u)",
                                     reg, L.header_pc);
            return false;
        }
    if (b.allow_b32_masks &&
        has_unpersisted_b32_mask_lifetime(ins, L.header_pc, L.backedge_pc, rs)) {
        log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                 "counted-loop B32 mask lifetime is not persisted across the "
                                 "loop (header pc=%u)",
                                 L.header_pc);
        return false;
    }
    const uint32_t preheader = b.cur_block;
    // Whether each VCC half holds tracked scalar data before the loop; the header phis below
    // replace the entries, so this is the last point the entry state is visible (#4680).
    const bool vcc_half_tracked_at_entry[2] = {rs.sreg.contains(106), rs.sreg.contains(107)};
    const uint32_t hdr = b.id(), check = b.id(), body = b.id(), cont = b.id(), merge = b.id();
    // Loop-carried PHIs likewise seed a missing preheader SGPR with zero.
    rs.scalar_presence_has_no_placeholders = false;
    b.emit_branch(hdr);
    b.emit_label(hdr);
    struct PhiRec {
        int reg;
        int dom;
        uint32_t phi;
        size_t patch;
    };   // dom: 0=vreg,1=sreg,2=scc,3=vcc,4=exec
    std::vector<PhiRec> phis;
    // #3133: a loop-carried entry-M0 token has no value to seed a header phi with, and `sget`
    // would supply the `uconst(0)` the token exists to withhold. Unlike an if merge, "untracked
    // after the join" is not expressible here -- the phi is built before the body is emitted,
    // and its back-edge operand is patched from whatever the body left, so both operands would
    // have to be fabricated. Reject the region instead, which is exactly what happened to every
    // shader containing this instruction before #3133.
    if (const int m0_dst = entry_m0_save_in_range(ins, L.header_pc, L.backedge_pc); m0_dst >= 0) {
        log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                 "entry-M0 save inside a loop body (s%d)", m0_dst);
        return false;
    }
    for (int r : cs)
        if (entry_m0_live(rs, r)) {
            log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                     "entry-M0 token is loop-carried (s%d)", r);
            return false;
        }
    for (int r : cv) {
        size_t p;
        uint32_t ph = b.emit_phi2(b.t_u32, walk.vget(r), preheader, p);
        rs.vreg[r] = ph;
        phis.push_back({r, 0, ph, p});
    }
    LoopBlanketCheck blanket_check(rs, cs, L.header_pc);
    for (int r : cs) {
        size_t p;
        uint32_t ph = b.emit_phi2(b.t_u32, walk.sget(r), preheader, p);
        rs.sreg[r] = ph;
        phis.push_back({r, 1, ph, p});
    }
    LaneSlotLoopCarry lane_slots(rs,
                                 placement);   // notes the preheader marks, before the header's
    mark_loop_carried(rs, cs, ins, L.header_pc, L.backedge_pc, blanket_check);
    // A poisoned (0) SCC live-in degrades to bfalse — the loop shapes re-produce SCC via their
    // in-loop s_cmp before any read, so the phi seed is dead in practice; 0 would be invalid SSA.
    {
        size_t p;
        uint32_t ph = b.emit_phi2(b.t_bool, rs.scc ? rs.scc : b.bfalse(), preheader, p);
        rs.scc = ph;
        phis.push_back({0, 2, ph, p});
    }
    if (rs.vcc) {
        size_t p;
        uint32_t ph = b.emit_phi2(b.t_bool, rs.vcc, preheader, p);
        rs.vcc = ph;
        phis.push_back({0, 3, ph, p});
    }
    if (carry_vertex_exec) {
        size_t p;
        uint32_t ph = b.emit_phi2(b.t_bool, rs.exec, preheader, p);
        rs.exec = ph;
        phis.push_back({0, 4, ph, p});
    }
    // V_WRITELANE spill slots are loop-carried state too (Kena 0x5007ad0000 keeps its loop
    // counter in v20 lane 40; without these phis the exit test read the preheader value).
    lane_slots.open(b, rs, ins, L.header_pc, L.backedge_pc, preheader);
    // The header executes again after the back-edge. A direct/SRT descriptor overwritten
    // anywhere in the loop is therefore not an invariant entry descriptor at header compile
    // time. An exact descriptor load in the header may establish fresh provenance afterward.
    invalidate_loop_descriptor_provenance(rs, scalar_may_writes);
    // Snapshot AFTER that invalidation: this is the alias state on the path that skips the body
    // entirely (a top-tested loop may run zero times). Met against at the loop merge so an alias
    // the BODY establishes cannot outlive it (#1773).
    const auto loop_entry_ud_alias = rs.sreg_ud_alias;
    b.emit_loopmerge(merge, cont);
    b.emit_branch(check);
    b.emit_label(check);
    // 3. Condition block: emit [header, exit_branch); the SCC exit becomes OpBranchConditional.
    if (!walk.emit(L.header_pc, L.exit_branch_pc)) return false;
    if (!scalar_condition_defined(b, rs, L.exit_branch_pc))
        return false;   // condition region left SCC poisoned: the exit test is unknowable
    // Snapshot condition-region register values (these dominate the merge — see defect A above).
    std::unordered_map<int, uint32_t> condv_val, conds_val;
    for (int r : condv) condv_val[r] = walk.vget(r);
    for (int r : conds) conds_val[r] = walk.sget(r);
    LoopCheckMarks check_marks = loop_check_marks(rs);   // #4706
    lane_slots.record_check(rs);
    const uint32_t cond_exec = rs.exec;
    const bool cond_exec_narrowed = rs.exec_narrowed;
    // VCC as the exit sees it (#4680). The merge's ONLY predecessor is this check block, so its
    // VCC -- the header phi if the region leaves VCC alone, a compare's mask if it redefines the
    // pair, 0 if it wrote a half as scalar data -- is what a post-loop reader must observe. The
    // header phi is not: after one trip its back-edge input may be the placeholder.
    const uint32_t cond_vcc = rs.vcc;
    // Which VCC halves the check block still tracks as scalar data. A mask write there erases
    // them, and the merge must then not hand on the body's scratch (#4526's finish_exit rule).
    const LoopVccCarry cond_vcc_halves(rs);
    // s_cbranch_scc0 exits when SCC==0 (so the loop CONTINUES when SCC!=0); scc1 is the inverse.
    uint32_t loop_cond = L.exit_on_scc0 ? rs.scc : b.bsel(rs.scc, b.bfalse(), b.btrue());
    b.emit_condbranch(loop_cond, body, merge);
    while (walk.idx < ins.size() && ins[walk.idx].pc < L.exit_branch_pc)
        ++walk.idx;   // (already past it)
    if (walk.idx < ins.size() && ins[walk.idx].pc == L.exit_branch_pc)
        ++walk.idx;   // skip the exit branch itself
    b.emit_label(body);
    // 4. Body [after exit_branch, back-edge). Must restore EXEC before looping (bail if left narrowed).
    if (!walk.emit(L.exit_branch_pc + 1, L.backedge_pc)) return false;
    if (rs.exec_narrowed && !guarded_narrow_entry && !carry_vertex_exec) {
        log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                 "counted-loop body leaves EXEC narrowed");
        return false;
    }
    if (walk.idx < ins.size() && ins[walk.idx].pc == L.backedge_pc)
        ++walk.idx;   // skip the back-edge branch
    if (!blanket_check.holds(b, rs, check_marks)) return false;   // #4749 review
    // 5. Continue block branches back to the header; patch each phi's back-edge (value = current, cont).
    b.emit_branch(cont);
    b.emit_label(cont);
    for (auto& pr : phis) {
        uint32_t nv = pr.dom == 0   ? walk.vget(pr.reg)
                      : pr.dom == 1 ? walk.sget(pr.reg)
                      : pr.dom == 2 ? rs.scc
                      : pr.dom == 3 ? rs.vcc
                                    : rs.exec;
        if (!nv && pr.dom == 3) {
            nv = LoopVccCarry::counted_backedge_value(b, ins, L.header_pc,
                                                      vcc_half_tracked_at_entry);
            if (!nv) return false;
        }
        if (!nv && pr.dom == 2)
            nv = b.bfalse();   // poisoned SCC back-edge value: false when dead in practice
        b.patch_phi(pr.patch, nv, cont);
    }
    if (!lane_slots.patch_backedge(b, rs, cont)) return false;
    b.emit_branch(hdr);
    // 6. Merge (loop exit): a condition-region reg keeps its exit-iteration (%check) value; a body-only
    //    reg (and scc) takes the header phi (its value when the loop exited). VCC takes the check
    //    block's value, which is the header phi unless the condition region redefined it (#4680).
    b.emit_label(merge);
    merge_ud_alias(rs, loop_entry_ud_alias);   // body-established aliases die here (#1773)
    for (auto& pr : phis) {
        if (pr.dom == 0)
            rs.vreg[pr.reg] = condv.count(pr.reg) ? condv_val[pr.reg] : pr.phi;
        else if (pr.dom == 1) {
            mark_loop_exit(rs, pr.reg, conds.count(pr.reg) != 0, check_marks);
            rs.sreg[pr.reg] = conds.count(pr.reg) ? conds_val[pr.reg] : pr.phi;
        }
        // SCC takes the phi (not a condition-region snapshot): reading a wave flag AFTER a loop is
        // not a real codegen pattern (flags are transient, consumed by their branch), so the A-class
        // exit-iteration refinement is intentionally omitted for it.
        else if (pr.dom == 2) {
            rs.scc = pr.phi;
            if (b.wave_size == 32 || rs.track_scc_definition) {
                // This path publishes the header phi, not the fresh check predicate.
                rs.scc_merge_placeholder = true;
                rs.scc_loop_blanket.clear();
            }
        } else if (pr.dom == 3)
            rs.vcc = cond_vcc;
        else
            rs.exec = cond_exec;
    }
    // The merge's only predecessor is the check block: each slot keeps the value it had there.
    LoopVccCarry::exit_without_phi(rs, phis, cond_vcc, false);   // #4848
    if (!lane_slots.finish_exit(b, rs, /*body_edge*/ false, 0, 0)) return false;
    // A VCC half the check block overwrote with a mask holds that mask's dword on exit, not the
    // body scratch its header phi carries; leave it untracked so a data read takes the exact
    // ballot or refuses loudly (#4680, the counted-loop form of #4526).
    cond_vcc_halves.finish_exit(rs);
    mark_loop_exit_slots(rs, check_marks);   // #4706
    lane_slots.refine_exit_marks(rs);   // #4749
    if (carry_vertex_exec) rs.exec_narrowed = cond_exec_narrowed;
    return true;
}

}   // namespace

RouteResult emit_counted_loop_route(RangeEmitter& walk, const CountedLoop& L,
                                    const ir::cfg::StatePlacement& placement,
                                    const EmitPostlude& emit_postlude) {
    if (!L.found) return RouteResult::NotTaken;
    Prelude prelude;
    if (const RouteResult admitted = admit_prelude(walk, L, prelude);
        admitted != RouteResult::Emitted)
        return admitted;
    if (!emit_prelude(walk, L, placement, prelude) ||
        !emit_loop(walk, L, placement, prelude.guarded_narrow_entry))
        return RouteResult::Refused;
    // 7. Post-loop body. Feed the suffix back through the ordinary body selector: with this
    // counted back-edge removed it can use the established nested forward-if/divergent-loop
    // structurizer. This composes a counted loop with a non-trivial shared postlude without
    // duplicating that CFG machinery or admitting arbitrary branches inside the counted loop.
    return emit_postlude(L.exit_pc, walk.safe) ? RouteResult::Emitted : RouteResult::Refused;
}

}   // namespace prosper::gpu::structured
