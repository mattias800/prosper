// loop_phis.cpp -- see loop_phis.hpp.
#include "gpu/recompiler/structured/loop_phis.hpp"

#include "gpu/recompiler/rdna2_cfg_scalar_merge.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include "gpu/recompiler/rdna2_structured_saved_masks.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>

namespace prosper::gpu::structured {

uint32_t LoopPhis::open(int dom, int reg, uint32_t type, uint32_t seed) {
    size_t patch = 0;
    const uint32_t phi = walk_.b.emit_phi2(type, seed, preheader_, patch);
    phis_.push_back({reg, dom, phi, patch});
    return phi;
}

void LoopPhis::open_vgprs(const std::set<int>& regs) {
    for (int reg : regs) walk_.rs.vreg[reg] = open(kPhiVgpr, reg, walk_.b.t_u32, walk_.vget(reg));
}

void LoopPhis::take_lost_words(const std::set<int>& sgprs) {
    for (int reg : sgprs)
        if (scalar_word_lost(walk_.rs, reg)) lost_words_[reg] = walk_.sget(reg);
}

void LoopPhis::open_sgprs(const std::set<int>& regs) {
    for (int reg : regs) {
        const auto lost = lost_words_.find(reg);
        const uint32_t seed = lost != lost_words_.end() ? lost->second : walk_.sget(reg);
        walk_.rs.sreg[reg] = open(kPhiSgpr, reg, walk_.b.t_u32, seed);
    }
}

void LoopPhis::open_scc() {
    auto& b = walk_.b;
    auto& scc = walk_.rs.scc;
    scc = open(kPhiScc, 0, b.t_bool, scc ? scc : lost_scc_marker(b));
}

void LoopPhis::open_vcc() {
    auto& vcc = walk_.rs.vcc;
    if (vcc) vcc = open(kPhiVcc, 0, walk_.b.t_bool, vcc);
}

void LoopPhis::open_exec() {
    auto& exec = walk_.rs.exec;
    exec = open(kPhiExec, 0, walk_.b.t_bool, exec);
}

std::vector<int> LoopPhis::open_masks(const std::function<bool(int)>& only_clears,
                                      const std::function<bool(int)>& may_write) {
    auto& masks = walk_.rs.sreg_bool;
    std::vector<int> keys;
    keys.reserve(masks.size());
    for (const auto& mask : masks) keys.push_back(mask.first);
    std::ranges::sort(keys);   // deterministic emission order
    for (int key : keys) {
        if (may_write && !may_write(key)) continue;
        const uint32_t entry = masks[key];
        const uint32_t phi = masks[key] = open(kPhiMask, key, walk_.b.t_bool, entry);
        if (entry && only_clears && !walk_.rs.sreg_bool_b32.contains(key) && only_clears(key))
            walk_.rs.exec_subset_of[phi] = entry;
    }
    return keys;
}

// The body put scalar data where the header has a mask. Any Bool will do when the next trip writes
// the register before it reads it, the rule of LoopVccCarry::backedge_value.
uint32_t LoopPhis::missing_mask_backedge(int reg) const {
    auto& b = walk_.b;
    const bool pair = b.wave_size != 32;
    for (int word = reg; word <= reg + (pair ? 1 : 0); ++word) {
        ScalarMergeBlocker blocker;
        if (sgpr_dead_at_merge(walk_.q.ins, header_pc_, word, ScalarMergeProof::AnyRead, &blocker,
                               pair))
            continue;
        log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                 "the lane mask in s%d is scalar data at the back-edge and s%d may "
                                 "be read from header pc=%u (blocker pc=%d kind=%s)",
                                 reg, word, header_pc_,
                                 blocker.pc == UINT32_MAX ? -1 : static_cast<int>(blocker.pc),
                                 blocker.kind);
        return 0;
    }
    return b.bfalse();
}

uint32_t LoopPhis::backedge_value(const LoopPhi& phi) const {
    const auto& rs = walk_.rs;
    switch (phi.dom) {
        case kPhiVgpr: return walk_.vget(phi.reg);
        case kPhiSgpr: return walk_.sget(phi.reg);
        case kPhiScc: return rs.scc;
        case kPhiVcc: return rs.vcc;
        case kPhiExec: return rs.exec;
        default: break;
    }
    const auto mask = rs.sreg_bool.find(phi.reg);
    return mask == rs.sreg_bool.end() ? missing_mask_backedge(phi.reg) : mask->second;
}

bool LoopPhis::patch_backedge(uint32_t cont, const std::function<uint32_t()>& vcc_backedge) const {
    auto& b = walk_.b;
    for (const LoopPhi& phi : phis_) {
        uint32_t value = backedge_value(phi);
        if (!value && phi.dom == kPhiVcc) {
            value = vcc_backedge();
            if (!value) return false;
        }
        if (!value && phi.dom == kPhiMask) return false;
        if (!value && phi.dom == kPhiScc) value = lost_scc_marker(b);
        b.patch_phi(phi.patch, value, cont);
        // CONFIDENCE: HIGH -- a phi of the value it entered with and itself is that value.
        if (phi.dom == kPhiExec) trace_loop_exec(walk_.rs, header_pc_, phi.phi, entry_exec_, value);
        if (phi.dom == kPhiExec && value == phi.phi)
            record_exec_equal(walk_.rs, phi.phi, entry_exec_);
    }
    return true;
}

LoopCheckValues::LoopCheckValues(const RangeEmitter& walk, const std::set<int>& condv,
                                 const std::set<int>& conds)
    : marks(loop_check_marks(walk.rs)), exec(walk.rs.exec), vcc(walk.rs.vcc), scc(walk.rs.scc),
      masks(walk.rs.sreg_bool), exec_narrowed(walk.rs.exec_narrowed),
      narrowed(walk.rs.sreg_bool_narrowed), masks_b32(walk.rs.sreg_bool_b32) {
    for (int reg : condv) vgprs[reg] = walk.vget(reg);
    for (int reg : conds) sgprs[reg] = walk.sget(reg);
    for (const auto& [reg, mask] : masks)
        for (int word = reg; word < reg + (masks_b32.contains(reg) ? 1 : 2); ++word)
            if (!walk.rs.sreg.contains(word)) mask_only_words.insert(word);
}

uint32_t LoopCheckValues::value_or_phi(const std::unordered_map<int, uint32_t>& values,
                                       const LoopPhi& phi) {
    const auto value = values.find(phi.reg);
    return value == values.end() ? phi.phi : value->second;
}

bool refuse_loop_entry_m0(RangeEmitter& walk, uint32_t header_pc, uint32_t backedge_pc,
                          const std::set<int>& carried) {
    const auto& diagnostic = walk.b.diagnostic;
    // Only an M0 that holds no word makes a save a token, and only the restore of a token leaves such
    // an M0. One that enters the loop as a word, beside no token, is therefore carried like any other.
    const bool m0_is_word = walk.rs.sreg.contains(124) && walk.rs.sreg_entry_m0.empty();
    if (const int m0_dst = entry_m0_save_in_range(walk.q.ins, header_pc, backedge_pc);
        m0_dst >= 0 && !m0_is_word) {
        log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                 "entry-M0 save inside a loop body (s%d)", m0_dst);
        return true;
    }
    // A copy of a token made in the body would come around the back edge as an invented zero.
    for (const auto& in : walk.q.ins)
        if (in.pc >= header_pc && in.pc < backedge_pc && copies_scalar_word(in) &&
            entry_m0_live(walk.rs, in.src[0].value)) {
            log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                     "entry-M0 token copied inside a loop body (s%d)",
                                     in.dst.value);
            return true;
        }
    for (int reg : carried)
        if (entry_m0_live(walk.rs, reg)) {
            log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                     "entry-M0 token is loop-carried (s%d)", reg);
            return true;
        }
    return false;
}

namespace {
// A mask that nothing reads from the header on is no longer one: the loop may reuse its word.
void forget_dead_loop_masks(RangeEmitter& walk, uint32_t header_pc,
                            const std::set<int>& scalar_may_writes) {
    auto& rs = walk.rs;
    const auto& b = walk.b;
    // A branch to the discard behind the first END is part of the program too.
    const auto& whole = b.saved_mask_liveness_instructions.empty()
                            ? walk.q.ins
                            : b.saved_mask_liveness_instructions;
    const ScalarMergeMaskWriteWidths widths = structured_mask_widths(b);
    for (int reg : scalar_may_writes) {
        if (!rs.sreg_bool_b32.contains(reg) ||
            !sgpr_dead_at_merge(whole, header_pc, reg, ScalarMergeProof::AnyRead, nullptr,
                                widths.carry_pair, widths))
            continue;
        rs.sreg_bool_b32.erase(reg);
        rs.sreg_bool.erase(reg);
        rs.sreg_bool_narrowed.erase(reg);
    }
}
}   // namespace

bool refuse_loop_b32_masks(RangeEmitter& walk, uint32_t header_pc, uint32_t backedge_pc,
                           const std::set<int>& scalar_may_writes) {
    forget_dead_loop_masks(walk, header_pc, scalar_may_writes);
    const auto& rs = walk.rs;
    const auto& diagnostic = walk.b.diagnostic;
    for (int reg : rs.sreg_bool_b32)
        if (scalar_may_writes.contains(reg)) {
            walk.b.structure_cannot_hold_a_mask = true;
            log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                     "loop body scalar-writes s%d while it holds a live B32 lane "
                                     "mask (header pc=%u)",
                                     reg, header_pc);
            return true;
        }
    if (!walk.b.allow_b32_masks ||
        !has_unpersisted_b32_mask_lifetime(walk.q.ins, header_pc, backedge_pc, rs))
        return false;
    walk.b.structure_cannot_hold_a_mask = true;
    log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                             "loop B32 mask lifetime is not persisted across the loop "
                             "(header pc=%u)",
                             header_pc);
    return true;
}

}   // namespace prosper::gpu::structured
