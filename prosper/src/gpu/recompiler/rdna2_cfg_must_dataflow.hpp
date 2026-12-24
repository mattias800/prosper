// Must-fact dataflow and the full-EXEC-mask predicate for CFG proofs.
#pragma once
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_pc_index.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prosper::gpu {

// ---------------------------------------------------------------------------------------------
// Workgroup-uniform wave branch (#1554).
//
// A compute `s_cbranch_vccz`/`vccnz` decides per WAVE, so two waves of one workgroup may take
// different arms. A guest `S_BARRIER` inside such an arm violates Vulkan's uniform-participation
// requirement for OpControlBarrier, so detect_forward_ifs rejects that combination.
//
// Real kernels nevertheless build some of these masks entirely out of launch state:
//
//     s_load_dwordx4        s[8:11], s[12:13], 0x20    ; s12:s13 is entry data
//     s_buffer_load_dwordx2 s[16:17], s[8:11], 0xc
//     s_add_i32             vcc_lo, s17, -1            ; VCC_LO used as scalar scratch
//     s_cmp_gt_u32          s16, 0
//     s_cselect_b64         s[10:11], exec, 0
//     s_cmp_eq_u32          s14, vcc_lo
//     s_cselect_b64         vcc, exec, 0
//     s_and_b64             vcc, vcc, s[10:11]
//     s_cbranch_vccz        END
//
// With EXEC full, VCC is nonzero exactly when the scalar predicate holds, and that predicate reads
// only compute launch SGPRs. recompile_compute seeds those from push-constant user data and from
// WorkGroupId system SGPRs (see the entry seeding in recompile_compute), both of which are identical
// for every wave of a workgroup — so the branch is workgroup-uniform and its arm may synchronize.
//
// Two obligations are proved independently and mechanically:
//
//   (1) EXEC is full at the branch on EVERY path. Without it, VCCZ is also true for a wave whose
//       EXEC happens to be empty, which is a genuinely per-wave property. A forward must-dataflow
//       proves this, so a loop that restores `s_mov_b64 exec, -1` before its back-edge still
//       qualifies while an arm that narrows EXEC does not.
//   (2) VCC is `SCC ? EXEC : 0`, optionally combined by s_and_b64/s_or_b64; every contributing SCC
//       comes from a scalar compare, and every scalar input traces to launch data.
//
// Everything not proved stays rejected: EXEC or SCC read as data, V_READFIRSTLANE/V_READLANE,
// VOPC-written masks, SGPRs above the launch range, and any definition reaching the branch from
// outside its own straight-line region unless it provably still holds its entry value.
//
// CONFIDENCE: HIGH — the accepted provenance set is closed and every rejection is fail-visible.

// Forward "must" dataflow over the decoded stream. `fact[i]` is true only when the tracked property
// holds at entry to ins[i] along EVERY path that reaches it. `gen` re-establishes the property,
// `kill` destroys it, and anything else passes it through. Every instruction starts out holding it and
// loses it once a predecessor does: the greatest fixpoint, which is what makes the result sound across
// back-edges. Returns an empty vector when the stream contains an edge this walk
// cannot resolve, so every caller treats "unanalyzable" as "not proved".
template <typename Gen, typename Kill>
std::vector<uint8_t> must_fact_at(const std::vector<Rdna2Inst>& ins, Gen&& gen, Kill&& kill,
                                  bool entry_holds) {
    if (ins.empty()) return {};
    constexpr size_t kNone = SIZE_MAX;
    std::vector<size_t> branch_to(ins.size(), kNone);
    for (size_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        if (in.is_end || in.fmt != Rdna2Format::SOPP || in.opcode < 0x02 || in.opcode > 0x09 ||
            in.opcode == 0x03)
            continue;
        const uint32_t target = branch_target(in);
        const size_t to = rdna2_index_of_pc(ins, target);
        if (to < ins.size())
            branch_to[i] = to;
        else if (target <= ins.back().pc)
            return {};   // an edge this walk cannot resolve
        // A target past the decoded stream is an early-out that terminates the wave; it
        // contributes no successor inside this function.
    }

    std::vector<uint8_t> fact(ins.size(), 1);
    std::vector<size_t> lost;   // the property fails on entry here, and nobody after was told yet
    const auto lose = [&](size_t at) {
        if (!fact[at]) return;
        fact[at] = 0;
        lost.push_back(at);
    };
    const auto lose_after = [&](size_t at) {
        if (ins[at].is_end) return;
        if (branch_to[at] != kNone) lose(branch_to[at]);
        const bool falls_through = ins[at].fmt != Rdna2Format::SOPP || ins[at].opcode != 0x02;
        if (falls_through && at + 1 < ins.size()) lose(at + 1);
    };
    if (!entry_holds) lose(0);
    for (size_t i = 0; i < ins.size(); ++i)
        if (kill(ins[i]) && !gen(ins[i])) lose_after(i);
    // A fact only ever goes from held to lost, so every instruction is visited at most once.
    while (!lost.empty()) {
        const size_t at = lost.back();
        lost.pop_back();
        if (!gen(ins[at])) lose_after(at);
    }
    return fact;
}

bool exec_write_sets_full_mask(const Rdna2Inst& in);
}   // namespace prosper::gpu
