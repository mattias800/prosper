// exec_loop.cpp -- one loop that leaves on EXEC, VCC or SCC.
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include "gpu/recompiler/fragment_loop_mask.hpp"
#include "gpu/recompiler/rdna2_lane_slot_carry.hpp"
#include "gpu/recompiler/rdna2_loop_exec_widening.hpp"
#include "gpu/recompiler/rdna2_loop_vcc_carry.hpp"
#include "gpu/recompiler/rdna2_loop_wave_scalar_route.hpp"
#include "gpu/recompiler/structured/loop_phis.hpp"
#include "gpu/recompiler/structured/regions.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <unordered_map>

namespace prosper::gpu::structured {

void find_fragment_mask_seeds(RangeEmitter& walk, const std::vector<DivLoop>& loops) {
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    if (b.is_fragment && b.wave_size == 64) {
        std::set<int> considered;
        for (const DivLoop& loop : loops) {
            for (const Rdna2Inst& in : ins) {
                if (in.pc < loop.header_pc || in.pc >= loop.backedge_pc ||
                    in.fmt != Rdna2Format::SOP2 || in.opcode < 0x0f || in.opcode > 0x1d ||
                    !(in.opcode & 1) || in.dst.kind != OperandKind::SGPR || in.dst.value < 0 ||
                    in.dst.value > 104 || (in.dst.value & 1) ||
                    !considered.insert(in.dst.value).second)
                    continue;
                const auto proof = prove_fragment_loop_mask(ins, in.dst.value, loop.header_pc);
                if (proof.admitted)
                    walk.fragment_mask_seed_pc.emplace(
                        in.dst.value, std::max(proof.definition_pc[0], proof.definition_pc[1]));
                log_recompile_diagnostic(b.diagnostic, "fragment-loop-mask", "consequent",
                                         "s%d header=%u admitted=%d reason=%s pc=%u wave=%u",
                                         in.dst.value, loop.header_pc, proof.admitted, proof.reason,
                                         proof.blocker_pc, b.wave_size);
            }
        }
    }
}

// Emit one EXEC/VCC/SCC-exit loop (#273/#615/#1554) as structured SPIR-V. Same block shape as
// the counted-loop path (hdr -> chk -> body -> cont -> hdr, exit chk->merge) with three
// differences: (1) fragment votes the complete wave's EXEC/VCC after the header recompute
// (other guarded stages consume this lane's bool); (2) the body is
// emitted RECURSIVELY (nested forward-execz if regions live inside it); (3) per-lane MASKS
// (VCC/EXEC/saved sreg_bool pairs) are loop-carried too, so each gets a header phi. At the
// merge, a register written in the condition region keeps its exit-iteration (chk) value —
// it dominates the merge — while body-written state takes the header phi (its value when the
// exiting check ran); masks CREATED inside the loop are dropped at the merge (an SSA id from
// inside the body does not dominate it — a later read then rejects loudly instead of
// emitting invalid SPIR-V). Execution tests cover both wave-vote outcomes and direct breaks.
bool RegionEmitter::emit_loop(const DivLoop& L) {
    const auto& q = walk.q;
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    auto& rs = walk.rs;
    // A loop-carried SGPR absent at the preheader receives a zero PHI input, so compact map
    // presence inside or after the loop cannot stand in for a scalar-lifetime MUST proof.
    rs.scalar_presence_has_no_placeholders = false;
    const bool entry_exec_narrowed = rs.exec_narrowed;
    const uint32_t loop_entry_exec = rs.exec;
    LoopExecSubset exec_proof(b, ins, L, rs);
    std::set<int> cv, cs, condv, conds, scalar_may_writes;
    loop_join_regs(ins, L, placement, cv, cs, condv, conds);
    walk.omit_promoted_scalar_phis(cs);
    walk.omit_promoted_scalar_phis(conds);
    loop_scalar_may_writes(ins, L.header_pc, L.backedge_pc, scalar_may_writes);
    for (int reg : rs.sreg_bool_b32)
        if (scalar_may_writes.contains(reg)) return false;
    if (b.allow_b32_masks && has_unpersisted_b32_mask_lifetime(ins, L.header_pc, L.backedge_pc, rs))
        return false;
    const uint32_t preheader = b.cur_block;
    const uint32_t hdr = b.id(), chk = b.id(), body = b.id(), cont = b.id(), merge = b.id();
    b.emit_branch(hdr);
    b.emit_label(hdr);
    if (refuse_loop_entry_m0(walk, L.header_pc, L.backedge_pc, cs)) return false;
    LoopPhis phis(walk, preheader);
    phis.open_vgprs(cv);
    LoopBlanketCheck blanket_check(rs, cs, L.header_pc, retry_gate(b, ins, L, exec_proof));
    phis.open_sgprs(cs);
    LaneSlotLoopCarry lane_slots(rs,
                                 placement);   // V_WRITELANE spill slots, as in the counted loop
    mark_loop_carried(rs, cs, ins, L.header_pc, L.backedge_pc, blanket_check);
    // Loop headers reproduce SCC before any read.
    phis.open_scc();
    phis.open_vcc();
    open_narrowing_loop_exec_phi(b, rs, preheader, phis.records(), exec_proof);
    const std::vector<int> mask_keys = phis.open_masks();
    lane_slots.open(b, rs, ins, L.header_pc, L.backedge_pc, preheader);
    invalidate_loop_descriptor_provenance(rs, scalar_may_writes);
    // See the sibling loop above: the zero-trip path carries these aliases, not the body's.
    const auto loop_entry_ud_alias = rs.sreg_ud_alias;
    b.emit_loopmerge(merge, cont);
    b.emit_branch(chk);
    b.emit_label(chk);
    // An EXEC-governed loop predicates vector writes. VCC/SCC-governed loops branch on their
    // represented predicate but do not themselves change EXEC, matching the hardware body.
    if (L.condition == DivLoop::Condition::Exec) rs.exec_narrowed = true;
    // A top-tested condition region is branch-free. For a bottom-tested EXEC loop the
    // same interval is the complete do-while body and may contain validated nested loops;
    // recurse so those children keep their own structured merges before the latch test.
    const uint32_t condition_entry_scc = rs.scc;
    if (L.bottom_tested) {
        if (!emit(L.header_pc, L.exit_branch_pc, L.exit_branch_pc)) return false;
    } else if (!walk.emit(L.header_pc, L.exit_branch_pc)) {
        if (walk.idx < ins.size())
            b.compute_store_loop_data_retry = closed_compute_store_loop_data_retry(
                b, rs, L, ins[walk.idx], loop_entry_exec, q.code, q.dwords);
        return false;
    }
    // A canonical SCC loop must compute a fresh representable scalar predicate on every
    // header visit. Reusing the header phi would admit stale SCC, while a B64 wave-mask
    // producer poisons rs.scc to zero; both remain fail-visible.
    if (L.condition == DivLoop::Condition::Scc &&
        (!scalar_condition_defined(b, rs, L.exit_branch_pc) || rs.scc == condition_entry_scc))
        return false;
    // chk-end snapshots: the exit path flows THROUGH this block, so these dominate the merge.
    std::unordered_map<int, uint32_t> condv_val, conds_val;
    for (int r : condv) condv_val[r] = walk.vget(r);
    for (int r : conds) conds_val[r] = walk.sget(r);
    LoopCheckMarks check_marks = loop_check_marks(rs);   // #4706
    const uint32_t exec_chk = rs.exec, vcc_chk = rs.vcc, scc_chk = rs.scc;
    const std::unordered_map<int, uint32_t> bool_chk = rs.sreg_bool;
    lane_slots.record_check(rs);
    LoopVccCarry vcc_carry(rs);   // #4508: a body may recycle VCC as scalar scratch
    uint32_t loop_cond = L.condition == DivLoop::Condition::Exec  ? rs.exec
                         : L.condition == DivLoop::Condition::Vcc ? rs.vcc
                                                                  : rs.scc;
    if (!loop_cond) return false;
    if (!L.continue_on_set) loop_cond = b.logical_not(loop_cond);
    // EXECZ/VCCZ are scalar wave decisions. Keeping every fragment invocation in the loop
    // until the complete guest wave becomes empty makes scalar state and nested wave votes
    // exact; vector writes remain predicated by the per-lane EXEC bool.
    if (b.is_fragment && L.condition != DivLoop::Condition::Scc &&
        !(L.condition == DivLoop::Condition::Vcc && rs.vcc == rs.vcc_wave_uniform &&
          vcc_exit_is_wave_uniform(ins, L.exit_branch_pc)))
        loop_cond = b.fragment_wave_any(loop_cond);
    const uint32_t chk_end = b.cur_block;
    b.emit_condbranch(loop_cond, body, merge);   // canonical exit: branch on continue predicate
    while (walk.idx < ins.size() && ins[walk.idx].pc < L.exit_branch_pc) ++walk.idx;
    if (walk.idx < ins.size() && ins[walk.idx].pc == L.exit_branch_pc)
        ++walk.idx;   // consume the exit branch
    b.emit_label(body);
    // Body (recursive: nested if regions + breaks); ends just before the back-edge.
    uint32_t direct_wave_continue = b.btrue();
    const DivLoop* prior_direct_wave_loop = active_direct_wave_loop_;
    uint32_t* prior_direct_wave_continue = active_direct_wave_continue_;
    active_direct_wave_loop_ = &L;
    active_direct_wave_continue_ = &direct_wave_continue;
    const bool body_ok =
        L.bottom_tested || emit(L.exit_branch_pc + 1, L.backedge_pc, L.backedge_pc);
    active_direct_wave_loop_ = prior_direct_wave_loop;
    active_direct_wave_continue_ = prior_direct_wave_continue;
    if (!body_ok || !blanket_check.holds(b, rs, check_marks)) return false;
    if (refuse_per_invocation_loop(b, ins, L, exec_proof, q.code, q.dwords)) return false;
    const bool body_exec_narrowed = rs.exec_narrowed;
    if (walk.idx < ins.size() && ins[walk.idx].pc == L.backedge_pc)
        ++walk.idx;   // consume the back-edge
    const uint32_t body_end = b.cur_block;
    // An unconditional back-edge can re-enable EXEC at the header. When an interior EXECZ
    // targets the loop exit, send the inactive invocation straight to the loop merge; the
    // ordinary path still reaches the continue block and patches the loop-carried phis.
    uint32_t continue_condition = direct_wave_continue;
    if (L.direct_exec_breaks) continue_condition = b.land(continue_condition, rs.exec);
    if (L.direct_exec_breaks || L.direct_wave_breaks)
        b.emit_condbranch(continue_condition, cont, merge);
    else
        b.emit_branch(cont);
    b.emit_label(cont);
    if (!phis.patch_backedge(cont, [&] { return vcc_carry.backedge_value(b, ins, L); }))
        return false;
    if (!lane_slots.patch_backedge(b, rs, cont) || !exec_proof.holds(b, rs)) return false;
    b.emit_branch(hdr);
    b.emit_label(merge);
    // Freeze both actual phi inputs before publishing any exit register or its marks.
    const RegState body_exit = rs;
    const LoopCheckMarks body_marks = loop_check_marks(body_exit);
    merge_ud_alias(rs, loop_entry_ud_alias);   // body-established aliases die here (#1773)
    for (const LoopPhi& pr : phis.records()) {
        if (pr.dom == kPhiVcc) {
            if (!vcc_carry.merge_exit(b, rs, vcc_chk, body_exit.vcc, L, chk_end, body_end))
                return false;
            continue;
        }
        uint32_t chk_value =
            pr.dom == kPhiVgpr   ? (condv.count(pr.reg) ? condv_val[pr.reg] : pr.phi)
            : pr.dom == kPhiSgpr ? (conds.count(pr.reg) ? conds_val[pr.reg] : pr.phi)
            : pr.dom == kPhiScc  ? (scc_chk ? scc_chk : b.bfalse())
            : pr.dom == kPhiExec ? exec_chk
                                 : (bool_chk.count(pr.reg) ? bool_chk.at(pr.reg) : pr.phi);
        uint32_t body_value =
            pr.dom == kPhiVgpr
                ? (body_exit.vreg.contains(pr.reg) ? body_exit.vreg.at(pr.reg) : b.uconst(0))
            : pr.dom == kPhiSgpr ? sreg_seed(b, body_exit, pr.reg)
            : pr.dom == kPhiScc  ? (body_exit.scc ? body_exit.scc : b.bfalse())
            : pr.dom == kPhiExec
                ? body_exit.exec
                : (body_exit.sreg_bool.count(pr.reg) ? body_exit.sreg_bool.at(pr.reg) : pr.phi);
        const uint32_t merged =
            (L.direct_exec_breaks || L.direct_wave_breaks) && chk_value != body_value
                ? b.emit_phi_2way(pr.dom <= kPhiSgpr ? b.t_u32 : b.t_bool, chk_value, chk_end,
                                  body_value, body_end)
                : chk_value;
        if (pr.dom == kPhiVgpr)
            rs.vreg[pr.reg] = merged;
        else if (pr.dom == kPhiSgpr) {
            mark_loop_exit(rs, pr.reg, conds.count(pr.reg) != 0, check_marks,
                           L.direct_exec_breaks || L.direct_wave_breaks ? &body_marks : nullptr);
            rs.sreg[pr.reg] = merged;
        } else if (pr.dom == kPhiScc) {
            rs.scc = merged;
            if (b.wave_size == 32 || rs.track_scc_definition) {
                rs.scc_merge_placeholder = check_marks.scc;
                rs.scc_loop_blanket = check_marks.scc_blanket;
                if (L.direct_exec_breaks || L.direct_wave_breaks) {
                    const bool hard = (check_marks.scc && check_marks.scc_blanket.empty()) ||
                                      (body_marks.scc && body_marks.scc_blanket.empty());
                    rs.scc_merge_placeholder |= body_marks.scc;
                    if (hard)
                        rs.scc_loop_blanket.clear();
                    else
                        rs.scc_loop_blanket.insert(body_marks.scc_blanket.begin(),
                                                   body_marks.scc_blanket.end());
                }
            }
        } else if (pr.dom == kPhiExec)
            rs.exec = merged;
        else
            rs.sreg_bool[pr.reg] = merged;
    }
    LoopVccCarry::exit_without_phi(rs, phis.records(), vcc_chk,
                                   L.direct_exec_breaks || L.direct_wave_breaks);
    if (!lane_slots.finish_exit(b, rs, L.direct_exec_breaks || L.direct_wave_breaks, chk_end,
                                body_end))
        return false;
    vcc_carry.finish_exit(rs);
    mark_loop_exit_slots(rs, check_marks, &body_marks);   // #4706
    if (!(L.direct_exec_breaks || L.direct_wave_breaks)) lane_slots.refine_exit_marks(rs);
    // Masks CREATED inside the loop: their ids do not dominate the merge — drop them.
    for (auto it = rs.sreg_bool.begin(); it != rs.sreg_bool.end();) {
        if (!std::binary_search(mask_keys.begin(), mask_keys.end(), it->first)) {
            rs.sreg_bool_narrowed.erase(it->first);
            rs.sreg_bool_b32.erase(it->first);
            it = rs.sreg_bool.erase(it);
        } else
            ++it;
    }
    // An execz exit leaves this lane inactive until the compiled restore. A vccz exit leaves
    // EXEC unchanged; preserve any narrowing that existed on entry or occurred in the body.
    rs.exec_narrowed = L.condition == DivLoop::Condition::Exec
                           ? true
                           : (entry_exec_narrowed || body_exec_narrowed);
    return true;
}

}   // namespace prosper::gpu::structured
