// regions.cpp -- the region walk, and the if and if/else joins.
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include "gpu/recompiler/rdna2_exec_skip_region.hpp"
#include "gpu/recompiler/rdna2_lane_slot_carry.hpp"
#include "gpu/recompiler/rdna2_structured_saved_masks.hpp"
#include "gpu/recompiler/diagnostics_enabled.hpp"
#include "gpu/recompiler/structured/overwritten_numbers.hpp"
#include "gpu/recompiler/structured/regions.hpp"

#include <algorithm>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>

namespace prosper::gpu::structured {

RegionEmitter::RegionEmitter(RangeEmitter& walk, const ir::cfg::StatePlacement& placement,
                             const std::vector<ForwardIf>& branches,
                             const std::vector<DivLoop>& loops,
                             const ir::cfg::RegionPolicy& loop_policy, bool detector_refused,
                             bool compute_wave_votes)
    : walk(walk), placement(placement),
      if_cursor(walk.q.ins, branches,
                ir::cfg::structured_if_policy(walk.b.is_compute, &walk.q.safe, walk.q.code,
                                              walk.q.dwords),
                detector_refused),
      loop_cursor(walk.q.ins, loops, loop_policy, detector_refused),
      compute_wave_votes(compute_wave_votes) {}

bool RegionEmitter::take_branch(const ForwardIf& F) {
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    auto& rs = walk.rs;
    walk.skip_branch(F.branch_pc);
    // Arm merges synthesize zero for a scalar absent on either predecessor. Keep the
    // branch-free prefix eligible for exact path-local proofs, then turn them off for
    // both arms and every successor of this construct.
    rs.scalar_presence_has_no_placeholders = false;
    // scc0/vccz/execz: branch (skip block) taken when the flag==0 → the block runs when
    // flag!=0; scc1/vccnz are the inverse. Compute and fragment reduce per-invocation
    // mask bits to the architecture's wave-wide "any lane active" predicate.
    // A poisoned SCC (0: last written by a 64-bit mask op) cannot condition a real
    // structured if — reject (the ISA-audit #879 stale-SCC consumer).
    if (!F.on_exec && !F.on_vcc && !scalar_condition_defined(b, rs, F.branch_pc)) {
        log_recompile_diagnostic(b.diagnostic, "compute-struct-reject", "terminal",
                                 b.wave_size == 32 ? "pc=%u reason=poisoned-scc"
                                                   : "poisoned SCC at branch pc=%u",
                                 F.branch_pc);
        return false;
    }
    if (F.on_vcc && !rs.vcc) {
        log_recompile_diagnostic(b.diagnostic, "compute-struct-reject", "terminal",
                                 "missing VCC at branch pc=%u", F.branch_pc);
        return false;
    }
    // Compute VCC/EXEC branches normally return through the exact guest-wave dispatcher.
    // The structured wave route accepts only top-level vote sites, where all
    // workgroup invocations may participate in the scratch barriers uniformly.
    if (b.is_compute && (F.on_exec || F.on_vcc) && !compute_wave_votes) {
        log_recompile_diagnostic(b.diagnostic, "compute-struct-reject", "terminal",
                                 "unavailable wave vote at branch pc=%u", F.branch_pc);
        return false;
    }
    // Lanes that have left a loop cast no vote, but their VCC bits still count.
    if (F.on_vcc && b.lost_scalars.loops_lanes_leave &&
        !(b.vcc_result == rs.vcc && b.vcc_result_block == b.cur_block) &&
        !exec_within(rs, rs.vcc, rs.exec)) {
        log_recompile_diagnostic(b.diagnostic, "compute-struct-reject", "terminal",
                                 "VCC vote without the lanes that left the loop at branch pc=%u",
                                 F.branch_pc);
        return false;
    }
    return true;
}

namespace {

// Whether `F` is a break that all lanes of the wave take together, by the vote on its mask. In the
// other stages an EXECZ break is taken by each lane at the end of the body (end_loop_body).
bool breaks_for_the_wave(const SpirvCompute& b, const DivLoop& loop, const ForwardIf& F) {
    if (!(loop.direct_wave_breaks && F.on_vcc) &&
        !(loop.direct_exec_breaks && F.on_exec && b.is_fragment))
        return false;
    return std::ranges::find(loop.break_pcs, F.branch_pc) != loop.break_pcs.end();
}

void forget_one_word_masks(RegState& rs, const std::set<int>& words) {
    for (int reg : words) {
        rs.sreg_bool_b32.erase(reg);
        rs.sreg_bool.erase(reg);
        rs.sreg_bool_narrowed.erase(reg);
        if (reg == 106) rs.vcc = 0;
    }
}
}   // namespace

uint32_t RegionEmitter::branch_condition(const ForwardIf& F) {
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    auto& rs = walk.rs;
    uint32_t cond_reg = F.on_exec ? rs.exec : (F.on_vcc ? rs.vcc : rs.scc);
    if (b.is_compute && (F.on_exec || F.on_vcc))
        cond_reg =
            b.native_subgroup_size ? b.native_wave_any(cond_reg) : b.guest_wave_any(cond_reg);
    else if (b.is_fragment && (F.on_exec || F.on_vcc) &&
             !(F.on_vcc && rs.vcc == rs.vcc_wave_uniform &&
               vcc_exit_is_wave_uniform(ins, F.branch_pc)))
        cond_reg = b.fragment_wave_any(cond_reg);
    // ADR 0028 route 2: tell lower_fragment_votes that the GUEST region this execz skips
    // holds no scalar, memory, wave-level or exit effect -- facts the SPIR-V cannot
    // carry. Only the forward execz one-arm form; the vote just taken is its sole user.
    // A loop break is a second user: the whole wave leaves by it.
    const bool breaks = active_direct_wave_loop_ && active_direct_wave_continue_ &&
                        breaks_for_the_wave(b, *active_direct_wave_loop_, F);
    if (b.is_fragment && F.on_exec && F.on_scc0 && !F.has_else && !breaks && cond_reg != rs.exec &&
        classify_exec_skip_region(ins, F.branch_pc, F.target_pc).clean())
        b.fragment_exec_skip_votes.push_back(cond_reg);
    const uint32_t exec_cond = F.on_scc0 ? cond_reg : b.bsel(cond_reg, b.bfalse(), b.btrue());
    if (breaks) *active_direct_wave_continue_ = b.land(*active_direct_wave_continue_, exec_cond);
    return exec_cond;
}

// A pixel wave skips by S_CBRANCH_VCCZ when no bit of VCC is set, so on that edge both words are the
// number zero, whatever the words were before (analyze_logical_data_demand relies on it).
void RegionEmitter::define_words_of_empty_vcc() {
    auto& rs = walk.rs;
    for (int word : {106, 107}) {
        rs.sreg[word] = walk.b.uconst(0);
        rs.sreg_merge_placeholder.erase(word);
        rs.sreg_loop_blanket.erase(word);
        rs.sreg_memory_pattern.erase(word);
        rs.unavailable_saved_mask_words.erase(word);
    }
}

bool RegionEmitter::leaves_active_loop(const ForwardIf& F) const {
    const DivLoop* L = active_direct_wave_loop_;
    // end_loop_body sends exactly these skipped edges to the loop merge: an execz one with its
    // empty EXEC, a vccz one with its own vote. An execnz back edge has neither flag.
    if (!L || F.has_else || F.target_pc != L->backedge_pc) return false;
    if (!(F.on_exec && F.on_scc0 && L->direct_exec_breaks) &&
        !(F.on_vcc && F.on_scc0 && L->direct_wave_breaks))
        return false;
    return std::find(L->break_pcs.begin(), L->break_pcs.end(), F.branch_pc) != L->break_pcs.end();
}

void RegionEmitter::record_backedge_words(BackedgeWords& words, const RegState& rs,
                                          const std::set<int>& registers) {
    // A break inside this arm ends where the arm does and recorded the same edge first, before its
    // own join; that record stands.
    for (int r : registers) words.try_emplace(r, carried_word_marks(rs, r));
}

uint32_t RegionEmitter::loop_continue() const {
    return active_direct_wave_continue_ ? *active_direct_wave_continue_ : 0;
}

// A break inside an arm is known in that arm only.
void RegionEmitter::join_loop_continue(uint32_t left, uint32_t left_block, uint32_t right,
                                       uint32_t right_block) {
    if (left == right) return;
    auto& b = walk.b;
    *active_direct_wave_continue_ = b.emit_phi_2way(b.t_bool, left, left_block, right, right_block);
}

// The one-word masks that only one of two joining edges holds (`rs` is one, `other` the masks of the
// other), if nothing reads any of them from the merge on. Such a word needs no validity phi: the
// next instruction to define it recreates the scalar or mask lifetime it should have.
std::optional<std::set<int>>
RegionEmitter::dead_one_word_masks(const std::unordered_set<int>& other, uint32_t branch_pc,
                                   uint32_t merge_pc) {
    auto& b = walk.b;
    std::set<int> differing;
    for (int reg : walk.rs.sreg_bool_b32)
        if (!other.contains(reg)) differing.insert(reg);
    for (int reg : other)
        if (!walk.rs.sreg_bool_b32.contains(reg)) differing.insert(reg);
    // A branch to the discard behind the first END is part of the program too.
    const auto& whole = b.saved_mask_liveness_instructions.empty()
                            ? walk.q.ins
                            : b.saved_mask_liveness_instructions;
    const ScalarMergeMaskWriteWidths widths = structured_mask_widths(b);
    ScalarMergeBlocker reader;
    const auto live = std::ranges::find_if(differing, [&](int reg) {
        reader = {};
        return !sgpr_dead_at_merge(whole, merge_pc, reg, ScalarMergeProof::AnyRead, &reader,
                                   widths.carry_pair, widths);
    });
    if (live == differing.end()) return differing;
    b.stage_reject_pc = branch_pc;
    b.stage_reject_reason = "structured-saved-mask-domain-missing-edge";
    log_recompile_diagnostic(b.diagnostic, "compute-struct-reject", "terminal",
                             "live b32 mask domain differs across branch pc=%u merge=%u s%d "
                             "read-at=%d (%s)",
                             branch_pc, merge_pc, *live, static_cast<int>(reader.pc), reader.kind);
    return std::nullopt;
}

bool RegionEmitter::emit_one_arm(const ForwardIf& F, uint32_t exec_cond) {
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    auto& rs = walk.rs;
    const uint32_t preblock = b.cur_block;   // block holding the OpBranchConditional
    const LaneSlotEdge pre_slots = LaneSlotEdge::of(rs, preblock);   // skipped edge
    std::set<int> ifv, ifs;
    if_join_regs(ins, F, F.target_pc, placement, ifv, ifs);
    walk.omit_promoted_scalar_phis(ifs);
    OverwrittenNumbers numbers(walk);
    numbers.add_range(F.branch_pc + 1, F.target_pc, ifs);
    std::unordered_map<int, uint32_t> pre_v, pre_s;
    for (int r : ifv) pre_v[r] = walk.vget(r);
    std::optional<RegState> arm_entry;   // what the arm starts from, when the skipped edge differs
    if (b.is_fragment && b.wave_size == 64 && F.on_vcc && F.on_scc0 &&
        (ifs.contains(106) || ifs.contains(107))) {
        arm_entry = rs;
        define_words_of_empty_vcc();
    }
    const auto pre_masks = structured_saved_mask_edge(b, rs);
    // The lanes on an edge that leaves the loop run no further lap: a word they lost matters to the
    // code after the loop and not to the header.
    const auto lost_on_leaving = [&](int r) {
        return leaves_active_loop(F) && scalar_word_lost(rs, r) &&
               sgpr_dead_at_merge(ins, active_direct_wave_loop_->exit_pc, r);
    };
    for (int r : ifs) pre_s[r] = lost_on_leaving(r) ? b.uconst(0) : walk.sget(r);
    // #3133: the SKIPPED edge's entry-M0 tokens. `sget` rendered each as uconst(0)
    // just now, which is exactly the fabrication the meet below refuses to phi.
    std::set<int> pre_entry_m0;
    for (int r : ifs)
        if (entry_m0_live(rs, r)) pre_entry_m0.insert(r);
    const auto pre_marks = merge_edge_marks(rs, ifs, F.on_exec && F.on_scc0);
    numbers.note_edge(rs, ifs);
    uint32_t pre_scc = rs.scc, pre_vcc = rs.vcc, pre_exec = rs.exec;
    const bool pre_narrowed = rs.exec_narrowed;
    // The SKIPPED edge keeps the pre-branch bits, so it keeps the pre-branch copy
    // aliases. Anything the arm establishes is true on one edge only (#1773).
    const auto pre_ud_alias = rs.sreg_ud_alias;
    if (arm_entry) rs = std::move(*arm_entry);
    const uint32_t pre_continue = loop_continue();
    uint32_t thenL = b.id(), mergeL = b.id();
    b.emit_selmerge(mergeL);
    b.emit_condbranch(exec_cond, thenL, mergeL);
    b.emit_label(thenL);
    if (!emit(F.branch_pc + 1, F.target_pc, F.target_pc)) return false;
    const uint32_t thenEnd = b.cur_block;   // last block of the then-body (nested ifs move it)
    numbers.note_edge(rs, ifs);
    // Any other skipped edge can reach the back edge too, so what an inner break knew no longer
    // holds there.
    if (leaves_active_loop(F)) {
        record_backedge_words(backedge_words_, rs, ifs);
        if (!backedge_masks_)
            backedge_masks_ = BackedgeMasks{rs.exec_narrowed, rs.sreg_bool_narrowed};
    } else {
        backedge_words_.clear();
        backedge_masks_.reset();
    }
    const auto then_masks = structured_saved_mask_edge(b, rs);
    std::unordered_map<int, uint32_t> then_v, then_s;
    for (int r : ifv) then_v[r] = walk.vget(r);
    for (int r : ifs) then_s[r] = walk.sget(r);
    uint32_t then_scc = rs.scc, then_vcc = rs.vcc, then_exec = rs.exec;
    const bool then_narrowed = rs.exec_narrowed;
    // The skipped edge retains the entry-time physical-word lifetime. A B32 mask
    // created or invalidated only in the taken arm therefore needs a validity phi,
    // which this narrow merge does not represent. Reject rather than attach the
    // taken arm's marker to the synthesized bool value on both paths.
    const auto dead_b32_at_merge = dead_one_word_masks(pre_masks.b32, F.branch_pc, F.target_pc);
    if (!dead_b32_at_merge) return false;
    b.emit_branch(mergeL);
    b.emit_label(mergeL);
    join_loop_continue(pre_continue, preblock, loop_continue(), thenEnd);
    for (int r : ifv) rs.vreg[r] = b.emit_phi_2way(b.t_u32, pre_v[r], preblock, then_v[r], thenEnd);
    std::vector<ScalarScopeJoin> scopes;
    for (int r : ifs) {   // `rs` is the taken arm; the skipped edge is `pre_*`
        join_merge_edge(rs, r, pre_marks, scopes);
        if (!join_entry_m0(rs, r, pre_entry_m0.count(r) != 0)) continue;   // #3133
        rs.sreg[r] = b.emit_phi_2way(b.t_u32, pre_s[r], preblock, then_s[r], thenEnd);
    }
    join_merge_scc_and_slots(rs, pre_marks);   // #4706
    if (then_scc != pre_scc)
        rs.scc = b.emit_phi_2way(b.t_bool, pre_scc ? pre_scc : lost_scc_marker(b), preblock,
                                 then_scc ? then_scc : lost_scc_marker(b), thenEnd);
    if (then_vcc != pre_vcc)
        rs.vcc = !pre_vcc || !then_vcc
                     ? 0u
                     : b.emit_phi_2way(b.t_bool, pre_vcc, preblock, then_vcc, thenEnd);
    // Merge EXEC; narrowing on either edge keeps post-merge writes predicated.
    if (then_exec != pre_exec)
        rs.exec = merge_exec_arm(b, rs, pre_exec, preblock, then_exec, thenEnd);
    for (const ScalarScopeJoin& scope : scopes) publish_scalar_scope_join(rs, scope);
    rs.exec_narrowed = pre_narrowed || then_narrowed;
    if (!join_structured_saved_masks(b, rs, pre_masks, then_masks, preblock, thenEnd, ins,
                                     F.branch_pc, F.target_pc))
        return false;
    numbers.leave_if(rs);
    walk.forget_promoted_scalar_words();
    join_lane_slots(b, rs, pre_slots, LaneSlotEdge::of(rs, thenEnd), F.branch_pc);
    forget_one_word_masks(rs, *dead_b32_at_merge);
    merge_ud_alias(rs, pre_ud_alias);   // meet against the skipped edge (#1773)
    return true;
}

// then = [branch_pc+1, sb_pc), whose s_branch is consumed; else = [target_pc, merge).
bool RegionEmitter::emit_two_arms(const ForwardIf& F, uint32_t exec_cond, uint32_t hi,
                                  uint32_t cont, uint32_t& resume) {
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    auto& rs = walk.rs;
    // IF/ELSE: then = [branch_pc+1, sb_pc) (its s_branch terminator is consumed);
    // else = [target_pc, merge). A merge escaping this region must be exactly the
    // enclosing continuation `cont` (the cascade shape) — the else-arm then runs to
    // `hi` and the merge coincides with the region end.
    uint32_t else_hi = F.merge_pc;
    if (F.merge_pc >= hi) {
        if (F.merge_pc != cont && F.merge_pc != hi) {
            log_recompile_diagnostic(b.diagnostic, "compute-struct-reject", "terminal",
                                     "escaping merge pc=%u merge=%u region=%u continuation=%u",
                                     F.branch_pc, F.merge_pc, hi, cont);
            return false;
        }
        else_hi = hi;
    }
    const RegState pre = rs;   // FULL snapshot: the else-arm re-runs from it
    std::set<int> wv, ws;   // regs written in EITHER arm
    if_join_regs(ins, F, else_hi, placement, wv, ws);
    walk.omit_promoted_scalar_phis(ws);
    const uint32_t pre_continue = loop_continue();
    OverwrittenNumbers numbers(walk);
    numbers.add_range(F.branch_pc + 1, F.sb_pc, ws);
    numbers.add_range(F.target_pc, else_hi, ws);
    uint32_t thenL = b.id(), elseL = b.id(), mergeL = b.id();
    b.emit_selmerge(mergeL);
    b.emit_condbranch(exec_cond, thenL, elseL);
    b.emit_label(thenL);
    if (!emit(F.branch_pc + 1, F.sb_pc, F.merge_pc)) return false;
    walk.skip_branch(F.sb_pc);   // the arm's s_branch
    const uint32_t thenEnd = b.cur_block;
    const auto then_masks = structured_saved_mask_edge(b, rs);
    std::unordered_map<int, uint32_t> then_v, then_s;
    for (int r : wv) then_v[r] = walk.vget(r);
    for (int r : ws) then_s[r] = walk.sget(r);
    std::set<int> then_entry_m0;   // #3133, the then edge's tokens
    for (int r : ws)
        if (entry_m0_live(rs, r)) then_entry_m0.insert(r);
    const MergeEdgeMarks then_marks = merge_edge_marks(rs, ws);   // #4706
    numbers.note_edge(rs, ws);
    uint32_t then_scc = rs.scc, then_vcc = rs.vcc, then_exec = rs.exec;
    const bool then_narrowed = rs.exec_narrowed;
    const auto then_written = rs.sreg_written;
    const auto then_ud_alias = rs.sreg_ud_alias;   // the then edge's alias claims
    const LaneSlotEdge then_slots = LaneSlotEdge::of(rs, thenEnd);
    const uint32_t then_continue = loop_continue();
    b.emit_branch(mergeL);
    rs = pre;   // else-arm starts from the pre-branch state
    if (then_continue) *active_direct_wave_continue_ = pre_continue;
    b.emit_label(elseL);
    if (!emit(F.target_pc, else_hi, F.merge_pc)) return false;
    const uint32_t elseEnd = b.cur_block;
    numbers.note_edge(rs, ws);
    const auto else_masks = structured_saved_mask_edge(b, rs);
    backedge_words_.clear();   // both arms may reach the back edge
    backedge_masks_.reset();
    std::unordered_map<int, uint32_t> else_s;
    for (int r : ws) else_s[r] = walk.sget(r);   // its edge is the else arm's last block
    b.emit_branch(mergeL);
    b.emit_label(mergeL);
    join_loop_continue(then_continue, thenEnd, loop_continue(), elseEnd);
    for (int r : wv) {
        uint32_t ev = walk.vget(r);
        if (then_v[r] != ev) rs.vreg[r] = b.emit_phi_2way(b.t_u32, then_v[r], thenEnd, ev, elseEnd);
    }
    std::vector<ScalarScopeJoin> scopes;
    for (int r : ws) {
        const uint32_t es = else_s[r];
        join_merge_edge(rs, r, then_marks, scopes);
        // `rs` is the else edge here (the then arm's state was rolled back).
        if (!join_entry_m0(rs, r, then_entry_m0.count(r) != 0)) continue;   // #3133
        if (then_s[r] != es) rs.sreg[r] = b.emit_phi_2way(b.t_u32, then_s[r], thenEnd, es, elseEnd);
    }
    join_merge_scc_and_slots(rs, then_marks);   // #4706
    if (then_scc != rs.scc)
        rs.scc = b.emit_phi_2way(b.t_bool, then_scc ? then_scc : lost_scc_marker(b), thenEnd,
                                 rs.scc ? rs.scc : lost_scc_marker(b), elseEnd);
    if (then_vcc != rs.vcc)
        rs.vcc = !then_vcc || !rs.vcc
                     ? 0u
                     : b.emit_phi_2way(b.t_bool, then_vcc, thenEnd, rs.vcc, elseEnd);
    if (then_exec != rs.exec) rs.exec = merge_exec_arm(b, rs, then_exec, thenEnd, rs.exec, elseEnd);
    for (const ScalarScopeJoin& scope : scopes) publish_scalar_scope_join(rs, scope);
    rs.exec_narrowed = then_narrowed || rs.exec_narrowed;
    rs.sreg_written.insert(then_written.begin(), then_written.end());
    for (int reg : then_written) rs.sreg_input.erase(reg);
    merge_ud_alias(rs, then_ud_alias);   // `rs` holds the else edge here (#1773)
    const auto dead_b32_at_merge = dead_one_word_masks(then_masks.b32, F.branch_pc, F.merge_pc);
    if (!dead_b32_at_merge) {
        b.structure_cannot_hold_a_mask = true;
        return false;
    }
    if (!join_structured_saved_masks(b, rs, then_masks, else_masks, thenEnd, elseEnd, ins,
                                     F.branch_pc, F.merge_pc))
        return false;
    numbers.leave_if(rs);
    walk.forget_promoted_scalar_words();
    join_lane_slots(b, rs, then_slots, LaneSlotEdge::of(rs, elseEnd), F.branch_pc);
    forget_one_word_masks(rs, *dead_b32_at_merge);
    resume = else_hi;   // continue after the merge (== hi for the escaping-cascade shape)
    return true;
}

bool RegionEmitter::emit(uint32_t lo, uint32_t hi, uint32_t cont) {
    for (;;) {
        const uint32_t next_br = if_cursor.next_before(hi);
        const uint32_t next_lp = loop_cursor.next_before(hi);
        if (next_lp < next_br) {   // a loop begins before the next if
            if (!walk.emit(lo, next_lp)) return false;
            const DivLoop& L = loop_cursor.take();
            if (!emit_loop(L)) return false;
            lo = L.exit_pc;
            continue;
        }
        if (!walk.emit(lo, next_br)) return false;
        if (next_br == hi) return true;
        const ForwardIf F = if_cursor.take();
        if (!take_branch(F)) return false;
        const uint32_t exec_cond = branch_condition(F);
        if (F.has_else) {
            if (!emit_two_arms(F, exec_cond, hi, cont, lo)) return false;
        } else {
            if (!emit_one_arm(F, exec_cond)) return false;
            lo = F.target_pc;
        }
    }
}

bool RegionEmitter::emit_program() {
    const auto& ins = walk.q.ins;
    auto& b = walk.b;
    // This enables existing wave operations; saved-mask DATA has a separate participation proof.
    // A structured loop/arm does not establish that save-time participants still execute.
    walk.wave_ok = b.is_fragment;
    if (!emit(0, UINT32_MAX, UINT32_MAX)) {
        if (diagnostics_enabled()) {
            const uint32_t next_pc = walk.idx < ins.size() ? ins[walk.idx].pc : UINT32_MAX;
            const uint32_t next_if = if_cursor.next_pc();
            const uint32_t next_loop = loop_cursor.next_pc();
            log_recompile_diagnostic(
                b.diagnostic, "compute-struct-reject", "consequent",
                "structured emission stopped next-pc=%u next-if=%u next-loop=%u", next_pc, next_if,
                next_loop);
        }
        return false;
    }
    return true;
}

}   // namespace prosper::gpu::structured
