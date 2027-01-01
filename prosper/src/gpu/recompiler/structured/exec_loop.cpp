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
#include "gpu/recompiler/structured/loop_full_masks.hpp"
#include "gpu/recompiler/structured/loop_phis.hpp"
#include "gpu/recompiler/structured/overwritten_numbers.hpp"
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

namespace {

bool leaves_early(const DivLoop& L) {
    return L.direct_exec_breaks || L.direct_wave_breaks;
}

// The predicate on which the loop goes round again; 0 when the condition region left none.
uint32_t continue_predicate(RangeEmitter& walk, const DivLoop& L) {
    auto& b = walk.b;
    const auto& rs = walk.rs;
    uint32_t condition = L.condition == DivLoop::Condition::Exec  ? rs.exec
                         : L.condition == DivLoop::Condition::Vcc ? rs.vcc
                                                                  : rs.scc;
    if (!condition) return 0;
    if (!L.continue_on_set) condition = b.logical_not(condition);
    // EXECZ/VCCZ are scalar wave decisions. Keeping every fragment invocation in the loop
    // until the complete guest wave becomes empty makes scalar state and nested wave votes
    // exact; vector writes remain predicated by the per-lane EXEC bool.
    if (b.is_fragment && L.condition != DivLoop::Condition::Scc &&
        !(L.condition == DivLoop::Condition::Vcc && rs.vcc == rs.vcc_wave_uniform &&
          vcc_exit_is_wave_uniform(walk.q.ins, L.exit_branch_pc)))
        condition = b.fragment_wave_any(condition);
    return condition;
}

// An unconditional back-edge can re-enable EXEC at the header. When an interior EXECZ
// targets the loop exit, send the inactive invocation straight to the loop merge; the
// ordinary path still reaches the continue block and patches the loop-carried phis.
// Not in a fragment: there `wave_continue` holds the vote at that branch. The wave leaves when no
// lane is on, and until then a lane that is off stays, for the scalars and masks of later turns.
void end_loop_body(RangeEmitter& walk, const DivLoop& L, uint32_t wave_continue, uint32_t cont,
                   uint32_t merge) {
    auto& b = walk.b;
    if (L.direct_exec_breaks && !b.is_fragment) wave_continue = b.land(wave_continue, walk.rs.exec);
    if (leaves_early(L))
        b.emit_condbranch(wave_continue, cont, merge);
    else
        b.emit_branch(cont);
}

// A compute loop on EXEC or VCC runs as long as this lane does (continue_predicate), and so does one
// on SCC with an EXECZ break (end_loop_body): a ballot in it misses the lanes that have left.
class LanesLeave {
public:
    LanesLeave(SpirvCompute& b, const DivLoop& L)
        : loops_(b.lost_scalars.loops_lanes_leave),
          counts_(b.is_compute &&
                  (L.condition != DivLoop::Condition::Scc || L.direct_exec_breaks)) {
        loops_ += counts_;
    }
    ~LanesLeave() { loops_ -= counts_; }
    LanesLeave(const LanesLeave&) = delete;
    LanesLeave& operator=(const LanesLeave&) = delete;

private:
    uint32_t& loops_;
    const uint32_t counts_;
};

// The merge of one loop: the check block's edge, joined with the body's when the body breaks out.
struct LoopExit {
    RangeEmitter& walk;
    const DivLoop& L;
    const LoopCheckValues& check;
    uint32_t check_end;
    // The end of the body. Freeze both before publishing any exit register or its marks.
    RegState body;
    LoopCheckMarks body_marks;
    uint32_t body_end;

    // Hands every carried register to the code after the loop. False when VCC has no value there.
    bool publish(const std::vector<LoopPhi>& phis, LoopVccCarry& vcc_carry);

private:
    void publish(const LoopPhi& phi);
    void publish_scc_marks();
    uint32_t check_value(const LoopPhi& phi) const;
    uint32_t body_value(const LoopPhi& phi) const;
};

uint32_t LoopExit::check_value(const LoopPhi& phi) const {
    switch (phi.dom) {
        case kPhiVgpr: return check.vgpr(phi);
        case kPhiSgpr: return check.sgpr(phi);
        case kPhiScc: return check.scc ? check.scc : lost_scc_marker(walk.b);
        case kPhiExec: return check.exec;
        default: return check.mask(phi);
    }
}

uint32_t LoopExit::body_value(const LoopPhi& phi) const {
    auto& b = walk.b;
    switch (phi.dom) {
        case kPhiVgpr: return body.vreg.contains(phi.reg) ? body.vreg.at(phi.reg) : b.uconst(0);
        case kPhiSgpr:
            return scalar_word_lost(body, phi.reg) ? lost_scalar_marker(b, phi.reg)
                                                   : sreg_seed(b, body, phi.reg);
        case kPhiScc: return body.scc ? body.scc : lost_scc_marker(b);
        case kPhiExec: return body.exec;
        default: return body.sreg_bool.contains(phi.reg) ? body.sreg_bool.at(phi.reg) : 0;
    }
}

void LoopExit::publish(const LoopPhi& phi) {
    auto& b = walk.b;
    auto& rs = walk.rs;
    const uint32_t at_check = check_value(phi), at_body = body_value(phi);
    if (phi.dom == kPhiMask && (!at_check || (leaves_early(L) && !at_body))) {
        // Not a mask on every way out, so there is none after the loop.
        rs.sreg_bool.erase(phi.reg);
        rs.sreg_bool_narrowed.erase(phi.reg);
        rs.sreg_bool_b32.erase(phi.reg);
        return;
    }
    const uint32_t merged = leaves_early(L) && at_check != at_body
                                ? b.emit_phi_2way(phi.dom <= kPhiSgpr ? b.t_u32 : b.t_bool,
                                                  at_check, check_end, at_body, body_end)
                                : at_check;
    // An early leave meets the ordinary exit here. Both masks can lie within an older one.
    if (phi.dom == kPhiExec || phi.dom == kPhiMask) record_exec_join(rs, merged, at_check, at_body);
    switch (phi.dom) {
        case kPhiVgpr: rs.vreg[phi.reg] = merged; break;
        case kPhiSgpr:
            mark_loop_exit(rs, phi.reg, check.writes_sgpr(phi.reg), check.marks,
                           leaves_early(L) ? &body_marks : nullptr);
            rs.sreg[phi.reg] = merged;
            break;
        case kPhiScc:
            rs.scc = check.scc || (leaves_early(L) && body.scc) ? merged : 0;
            publish_scc_marks();
            break;
        case kPhiExec: rs.exec = merged; break;
        default: rs.sreg_bool[phi.reg] = merged; break;
    }
}

bool LoopExit::publish(const std::vector<LoopPhi>& phis, LoopVccCarry& vcc_carry) {
    for (const LoopPhi& phi : phis) {
        if (phi.dom != kPhiVcc)
            publish(phi);
        else if (!vcc_carry.merge_exit(walk.b, walk.rs, check.vcc, body.vcc, L, check_end,
                                       body_end))
            return false;
    }
    return true;
}

void LoopExit::publish_scc_marks() {
    auto& rs = walk.rs;
    if (walk.b.wave_size != 32 && !rs.track_scc_definition) return;
    rs.scc_merge_placeholder = check.marks.scc;
    rs.scc_loop_blanket = check.marks.scc_blanket;
    if (!leaves_early(L)) return;
    const bool hard = (check.marks.scc && check.marks.scc_blanket.empty()) ||
                      (body_marks.scc && body_marks.scc_blanket.empty());
    rs.scc_merge_placeholder |= body_marks.scc;
    if (hard)
        rs.scc_loop_blanket.clear();
    else
        rs.scc_loop_blanket.insert(body_marks.scc_blanket.begin(), body_marks.scc_blanket.end());
}

// Masks CREATED inside the loop: their ids do not dominate the merge — drop them. `carried` is
// sorted.
void drop_masks_not_carried(RegState& rs, const std::vector<int>& carried) {
    for (auto it = rs.sreg_bool.begin(); it != rs.sreg_bool.end();) {
        if (!std::binary_search(carried.begin(), carried.end(), it->first)) {
            rs.sreg_bool_narrowed.erase(it->first);
            rs.sreg_bool_b32.erase(it->first);
            it = rs.sreg_bool.erase(it);
        } else
            ++it;
    }
}

// ... except those the check block holds: it is the merge's only predecessor. A bottom-tested loop
// saves EXEC in its body and restores it, or hands the save on, after the last pass. Ninja Gaiden 4
// copies such a save to VCC behind the loop, and without the mask it was two lost dwords.
void keep_masks_of_check(RegState& rs, const LoopCheckValues& check,
                         const std::vector<int>& carried) {
    for (const auto& [reg, mask] : check.masks) {
        if (std::ranges::binary_search(carried, reg)) continue;
        rs.sreg_bool[reg] = mask;
        const auto narrowed = check.narrowed.find(reg);
        if (narrowed != check.narrowed.end()) rs.sreg_bool_narrowed[reg] = narrowed->second;
        const bool one_word = check.masks_b32.contains(reg);
        if (one_word) rs.sreg_bool_b32.insert(reg);
        for (int word = reg; word < reg + (one_word ? 1 : 2); ++word)
            if (check.mask_only_words.contains(word)) rs.sreg.erase(word);
    }
}

}   // namespace

bool RegionEmitter::emit_loop_condition(const DivLoop& L, uint32_t loop_entry_exec) {
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    auto& rs = walk.rs;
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
                b, rs, L, ins[walk.idx], loop_entry_exec, walk.q.code, walk.q.dwords);
        return false;
    }
    // A canonical SCC loop must compute a fresh representable scalar predicate on every
    // header visit. Reusing the header phi would admit stale SCC, while a B64 wave-mask
    // producer poisons rs.scc to zero; both remain fail-visible.
    return L.condition != DivLoop::Condition::Scc ||
           (scalar_condition_defined(b, rs, L.exit_branch_pc) && rs.scc != condition_entry_scc);
}

bool RegionEmitter::emit_loop_body(const DivLoop& L, uint32_t& wave_continue) {
    const DivLoop* prior_loop = active_direct_wave_loop_;
    uint32_t* prior_continue = active_direct_wave_continue_;
    backedge_words_.clear();
    backedge_masks_.reset();
    active_direct_wave_loop_ = &L;
    active_direct_wave_continue_ = &wave_continue;
    const bool emitted =
        L.bottom_tested || emit(L.exit_branch_pc + 1, L.backedge_pc, L.backedge_pc);
    active_direct_wave_loop_ = prior_loop;
    active_direct_wave_continue_ = prior_continue;
    return emitted;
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
    const uint32_t loop_entry_exec = rs.exec;
    LoopExecSubset exec_proof(b, ins, L, rs);
    LoopWrites writes(ins, L, placement);
    walk.omit_promoted_scalar_phis(writes.sgprs);
    walk.omit_promoted_scalar_phis(writes.condition_sgprs);
    if (refuse_loop_b32_masks(walk, L.header_pc, L.backedge_pc, writes.scalar_may)) return false;
    OverwrittenNumbers numbers(walk);
    numbers.add_range(L.header_pc, L.backedge_pc, writes.sgprs);
    numbers.prefer_masks(L.header_pc, L.backedge_pc, rs, writes.sgprs);
    numbers.add_condition(L.header_pc, L.exit_branch_pc, writes.condition_sgprs);
    const uint32_t preheader = b.cur_block;
    const uint32_t hdr = b.id(), chk = b.id(), body = b.id(), cont = b.id(), merge = b.id();
    LoopPhis phis(walk, preheader, L.header_pc);
    phis.take_lost_words(writes.sgprs);
    b.emit_branch(hdr);
    b.emit_label(hdr);
    if (refuse_loop_entry_m0(walk, L.header_pc, L.backedge_pc, writes.sgprs)) return false;
    const LanesLeave lanes_leave(b, L);
    phis.open_vgprs(writes.vgprs);
    LoopBlanketCheck blanket_check(rs, writes.sgprs, L.header_pc,
                                   retry_gate(b, ins, L, exec_proof));
    phis.open_sgprs(writes.sgprs);
    LaneSlotLoopCarry lane_slots(rs,
                                 placement);   // V_WRITELANE spill slots, as in the counted loop
    mark_loop_carried(rs, writes.sgprs, ins, L.header_pc, L.backedge_pc, blanket_check);
    // Loop headers reproduce SCC before any read.
    phis.open_scc();
    phis.open_vcc();
    open_narrowing_loop_exec_phi(b, rs, preheader, phis.records(), exec_proof);
    // Fragment loops only, as for the checked EXEC proof: every lane stays until the wave leaves.
    const std::vector<int> mask_keys = phis.open_masks(
        [&](int reg) { return b.is_fragment && loop_only_clears_mask(ins, L, reg); },
        [&](int reg) { return loop_may_write_mask(b, ins, L, reg); });
    const LoopNarrowing narrowing(b, rs, ins, L);
    lane_slots.open(b, rs, ins, L.header_pc, L.backedge_pc, preheader);
    invalidate_loop_descriptor_provenance(rs, writes.scalar_may);
    // See the sibling loop above: the zero-trip path carries these aliases, not the body's.
    const auto loop_entry_ud_alias = rs.sreg_ud_alias;
    b.emit_loopmerge(merge, cont);
    b.emit_branch(chk);
    b.emit_label(chk);
    if (!emit_loop_condition(L, loop_entry_exec)) return false;
    // The exit path flows THROUGH this block, so its values dominate the merge.
    LoopCheckValues check(walk, writes.condition_vgprs, writes.condition_sgprs);
    numbers.note_check(rs);
    lane_slots.record_check(rs);
    LoopVccCarry vcc_carry(rs);   // #4508: a body may recycle VCC as scalar scratch
    const uint32_t loop_cond = continue_predicate(walk, L);
    if (!loop_cond) return false;
    const uint32_t chk_end = b.cur_block;
    b.emit_condbranch(loop_cond, body, merge);   // canonical exit: branch on continue predicate
    walk.skip_through_branch(L.exit_branch_pc);
    b.emit_label(body);
    // Body (recursive: nested if regions + breaks); ends just before the back-edge.
    uint32_t direct_wave_continue = b.btrue();
    if (!emit_loop_body(L, direct_wave_continue)) return false;
    const auto backedge_words = std::exchange(backedge_words_, {});
    const auto backedge_masks = std::exchange(backedge_masks_, {});
    if (!blanket_check.holds(b, rs, check.marks, backedge_words)) return false;
    if (refuse_per_invocation_loop(b, ins, L, exec_proof, q.code, q.dwords)) return false;
    const bool body_exec_narrowed = rs.exec_narrowed;
    walk.skip_branch(L.backedge_pc);
    const uint32_t body_end = b.cur_block;
    end_loop_body(walk, L, direct_wave_continue, cont, merge);
    b.emit_label(cont);
    if (!phis.patch_backedge(cont, [&] { return vcc_carry.backedge_value(b, ins, L); }))
        return false;
    if (!lane_slots.patch_backedge(b, rs, cont) || !exec_proof.holds(b, rs) ||
        !narrowing.holds(b, rs, backedge_masks))
        return false;
    b.emit_branch(hdr);
    b.emit_label(merge);
    LoopExit exit{walk, L, check, chk_end, rs, loop_check_marks(rs), body_end};
    walk.forget_promoted_scalar_words();
    merge_ud_alias(rs, loop_entry_ud_alias);   // body-established aliases die here (#1773)
    if (!exit.publish(phis.records(), vcc_carry)) return false;
    numbers.leave_loop(rs, !leaves_early(L));
    LoopVccCarry::exit_without_phi(rs, phis.records(), check.vcc, leaves_early(L));
    if (!lane_slots.finish_exit(b, rs, leaves_early(L), chk_end, body_end)) return false;
    vcc_carry.finish_exit(rs);
    mark_loop_exit_slots(rs, check.marks, &exit.body_marks);   // #4706
    if (!leaves_early(L)) lane_slots.refine_exit_marks(rs);
    drop_masks_not_carried(rs, mask_keys);
    if (!leaves_early(L)) keep_masks_of_check(rs, check, mask_keys);
    // An execz exit leaves this lane inactive until the compiled restore. Every other exit takes
    // EXEC and the masks from the check block, and from the end of the body when that leaves too.
    rs.exec_narrowed = L.condition == DivLoop::Condition::Exec || check.exec_narrowed ||
                       (leaves_early(L) && body_exec_narrowed);
    for (auto& [mask, narrowed] : rs.sreg_bool_narrowed) {
        const auto at_check = check.narrowed.find(mask);
        narrowed =
            at_check == check.narrowed.end() || at_check->second || (leaves_early(L) && narrowed);
    }
    return true;
}

}   // namespace prosper::gpu::structured
