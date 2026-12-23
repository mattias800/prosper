// loop_phis.cpp -- see loop_phis.hpp.
#include "gpu/recompiler/structured/loop_phis.hpp"

#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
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
    return mask == rs.sreg_bool.end() ? phi.phi : mask->second;
}

bool LoopPhis::patch_backedge(uint32_t cont, const std::function<uint32_t()>& vcc_backedge) const {
    auto& b = walk_.b;
    for (const LoopPhi& phi : phis_) {
        uint32_t value = backedge_value(phi);
        if (!value && phi.dom == kPhiVcc) {
            value = vcc_backedge();
            if (!value) return false;
        }
        if (!value && phi.dom == kPhiScc) value = lost_scc_marker(b);
        b.patch_phi(phi.patch, value, cont);
    }
    return true;
}

LoopCheckValues::LoopCheckValues(const RangeEmitter& walk, const std::set<int>& condv,
                                 const std::set<int>& conds)
    : marks(loop_check_marks(walk.rs)), exec(walk.rs.exec), vcc(walk.rs.vcc), scc(walk.rs.scc),
      masks(walk.rs.sreg_bool), exec_narrowed(walk.rs.exec_narrowed),
      narrowed(walk.rs.sreg_bool_narrowed) {
    for (int reg : condv) vgprs[reg] = walk.vget(reg);
    for (int reg : conds) sgprs[reg] = walk.sget(reg);
}

uint32_t LoopCheckValues::value_or_phi(const std::unordered_map<int, uint32_t>& values,
                                       const LoopPhi& phi) {
    const auto value = values.find(phi.reg);
    return value == values.end() ? phi.phi : value->second;
}

bool refuse_loop_entry_m0(RangeEmitter& walk, uint32_t header_pc, uint32_t backedge_pc,
                          const std::set<int>& carried) {
    const auto& diagnostic = walk.b.diagnostic;
    if (const int m0_dst = entry_m0_save_in_range(walk.q.ins, header_pc, backedge_pc);
        m0_dst >= 0) {
        log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                 "entry-M0 save inside a loop body (s%d)", m0_dst);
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

bool refuse_loop_b32_masks(const RangeEmitter& walk, uint32_t header_pc, uint32_t backedge_pc,
                           const std::set<int>& scalar_may_writes) {
    const auto& rs = walk.rs;
    const auto& diagnostic = walk.b.diagnostic;
    for (int reg : rs.sreg_bool_b32)
        if (scalar_may_writes.contains(reg)) {
            log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                     "loop body scalar-writes s%d while it holds a live B32 lane "
                                     "mask (header pc=%u)",
                                     reg, header_pc);
            return true;
        }
    if (!walk.b.allow_b32_masks ||
        !has_unpersisted_b32_mask_lifetime(walk.q.ins, header_pc, backedge_pc, rs))
        return false;
    log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                             "loop B32 mask lifetime is not persisted across the loop "
                             "(header pc=%u)",
                             header_pc);
    return true;
}

}   // namespace prosper::gpu::structured
