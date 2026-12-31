// case_exit.cpp -- how a case selects the next one.
#include "gpu/recompiler/dispatcher/dispatch_case.hpp"
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"
#include "gpu/recompiler/rdna2_wave32_dispatch_words.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace prosper::gpu::dispatcher {
namespace {

// True when `target`, past this region's end, only ends the program.
bool proven_exit_target(const DispatchEmission& e, uint32_t target) {
    const auto& shape = e.plan.shape;
    const auto& request = e.request;
    if (target <= shape.end_pc || !request.code || target >= request.dwords) return false;
    std::vector<Rdna2Inst> tail;
    rdna2_walk(request.code + target, request.dwords - target, tail);
    for (const auto& in : tail) {
        if (in.is_end) return true;
        if (in.fmt == Rdna2Format::SOPP && in.opcode == 0x00) continue;
        break;
    }
    return false;
}

// True when `target`, past this region's end, throws the pixels that reach it away: it clears EXEC and
// signs off with a null export whose valid-mask bit takes that EXEC, `exp ... off done vm`. Compilers
// put it after the program's end for a wave that has no pixel left.
bool kill_exit_target(const DispatchEmission& e, uint32_t target) {
    const auto& request = e.request;
    if (!e.b.is_fragment || target <= e.plan.shape.end_pc || !request.code ||
        target >= request.dwords)
        return false;
    std::vector<Rdna2Inst> tail;
    rdna2_walk(request.code + target, request.dwords - target, tail);
    bool cleared = false, signed_off = false;
    for (const auto& in : tail) {
        if (in.is_end) return signed_off;
        if (in.fmt == Rdna2Format::SOPP && in.opcode == 0x00) continue;
        if (signed_off) return false;
        if (!cleared) {
            const bool whole_exec = in.opcode == kSop1OpcodeMovB64 ||
                                    (in.opcode == kSop1OpcodeMovB32 && e.b.wave_size == 32);
            if (in.fmt != Rdna2Format::SOP1 || !whole_exec || in.dst.value != 126 ||
                in.src[0].kind != OperandKind::InlineInt || in.src[0].value != 0)
                return false;
            cleared = true;
            continue;
        }
        constexpr uint32_t kDone = 1u << 11, kValidMask = 1u << 12;
        const uint32_t word = request.code[target + in.pc];
        if (in.fmt != Rdna2Format::EXP || in.exp_en ||
            (word & (kDone | kValidMask)) != (kDone | kValidMask))
            return false;
        signed_off = true;
    }
    return false;
}

void report_missing_successor(const DispatchEmission& e, uint32_t pc) {
    auto& b = e.b;
    const auto& shape = e.plan.shape;
    const auto& blocks = e.plan.blocks;
    log_recompile_diagnostic(b.diagnostic, "compute-cfg-successor-reject", "terminal",
                             "pc=%u end=%u blocks=%zu", pc, shape.end_pc,
                             blocks.block_for_pc.size());
    std::string edges;
    char successor[32];
    for (const auto& entry : blocks.block_for_pc) {
        const int written = std::snprintf(successor, sizeof successor, " %u", entry.first);
        if (written > 0)
            edges.append(successor,
                         std::min<size_t>(static_cast<size_t>(written), sizeof(successor) - 1));
    }
    log_recompile_diagnostic(b.diagnostic, "compute-cfg-successors", "terminal", "%s",
                             edges.c_str());
}

// Continues at guest `pc`, which must begin a case or be a proven exit.
bool set_next(DispatchEmission& e, uint32_t pc) {
    auto& b = e.b;
    const auto& shape = e.plan.shape;
    const auto& blocks = e.plan.blocks;
    const auto& groups = e.plan.groups;
    auto found = blocks.block_for_pc.find(pc);
    if (pc > shape.end_pc) {
        if (kill_exit_target(e, pc))
            b.discard_unless(e.no);
        else if (!proven_exit_target(e, pc))
            return false;
        b.store_function(e.vars.active, e.no);
    } else if (found == blocks.block_for_pc.end()) {
        if (diagnostics_enabled()) report_missing_successor(e, pc);
        return false;
    } else if (groups.dispatch_for_block[found->second] == UINT32_MAX)
        return false;
    else
        b.store_function(e.vars.pc, b.uconst(groups.dispatch_for_block[found->second]));
    return true;
}

const char* successor_reject_reason(ServiceKind kind) {
    switch (kind) {
        case ServiceKind::Mbcnt: return "mbcnt-successor";
        case ServiceKind::Append: return "append-successor";
        case ServiceKind::LdsStore: return "lds-store-successor";
        case ServiceKind::LdsFminmax: return "lds-fminmax-successor";
        case ServiceKind::Swizzle: return "swizzle-successor";
        case ServiceKind::Bpermute: return "bpermute-successor";
        case ServiceKind::FragmentDppMinRowShr: return "dpp-min-row-shr-successor";
        case ServiceKind::ComputeDppRowShr: return "dpp-add-row-shr-successor";
        case ServiceKind::ComputeDppRowRor8: return "dpp-row-ror8-successor";
        case ServiceKind::ComputeDppQuadOr: return "dpp-quad-or-successor";
        case ServiceKind::ComputeDppAddRowMask: return "dpp-add-row-mask-successor";
        case ServiceKind::MaskFfbh: return "mask-ffbh-successor";
        case ServiceKind::MaskShift: return "mask-shift-successor";
        case ServiceKind::MaskReduction: return "mask-reduction-successor";
        case ServiceKind::PacketWqm: return "packet-wqm-successor";
        case ServiceKind::Readlane: return "portable-readlane-successor";
        case ServiceKind::MaskZeroCompare: return "mask-compare-successor";
        case ServiceKind::ExecSavedMaskCompare: return "exec-saved-mask-compare-successor";
        case ServiceKind::SavedMaskPairCompare: return "saved-mask-pair-compare-successor";
        case ServiceKind::VopcMaskZeroCompare: return "vopc-mask-compare-successor";
        case ServiceKind::B64MaskSccVote: return "b64-mask-scc-successor";
        case ServiceKind::GuestBarrier: return "barrier-successor";
        default: return "service-successor";
    }
}

// `s_cbranch_vccz` and `s_cbranch_vccnz` test the VCC register, and that may hold a number instead of a
// compare result: a compiler reloads a spilled constant into the pair and branches on it (Silent Hill
// 2's pixel program 0x4c011cb000). Returns "the number is not zero", or 0 when a word is missing, may be
// a stand-in for a missing one, or can differ between the lanes of the wave.
uint32_t vcc_number_is_nonzero(SpirvCompute& b, const RegState& state) {
    if (state.vcc) return 0;
    uint32_t bits = 0;
    for (int word = 106; word < (state.vector_wave_size == 32 ? 107 : 108); ++word) {
        uint32_t value = 0;
        if (!native_logical_data_word(state, word, value) ||
            sreg_word_may_be_fabricated(state, word) || state.lane_local_scalars.contains(value))
            return 0;
        bits = bits ? b.ibin(Op_BitwiseOr, bits, value) : value;
    }
    return b.ucmp(Op_INotEqual, bits, b.uconst(0));
}

// The Bool that takes a graphics EXEC or VCC branch.
uint32_t graphics_branch_condition(DispatchEmission& e, const RegState& state,
                                   const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& ins = e.request.ins;
    const uint32_t lane_condition = in.opcode <= 0x07 ? state.vcc : state.exec;
    // #3573. s_cbranch_execz/execnz/vccz/vccnz are SCALAR branches: the condition is
    // "is the whole wave's 64-bit mask zero", not "is this lane's bit set". Taking the
    // lane bit is observably wrong as soon as the guarded block writes emulated scalar
    // state read past the merge -- on hardware every lane of the wave sees that write,
    // here only the entering invocations do. That mechanism is not speculative: it is
    // recorded in RECOMPILER_REMAINING.md's Ruled out section as DOLL's FXAA (#273),
    // where a guard-only predicate was falsified, and the wave64 relaxation has been
    // attempted and rejected four times.
    //
    // The FRAGMENT stage takes the vote here, because until now the SAME fragment shader
    // was lowered two different ways depending on which route its CFG took -- a wave vote
    // when `detect_forward_ifs` structured it, a lane-local bit when it fell through to
    // this dispatcher. Two lowerings of one instruction is the sharpest evidence that one
    // of them is wrong, independent of any argument about which; they now agree.
    //
    // The VERTEX stage deliberately still takes the lane bit. The REASON is that an
    // ordinary VS has no proven lane identity: `rdna2_alu_support.hpp`'s
    // `inline_int_mask_bit` refuses the vertex case outright with exactly that argument,
    // and `recompile_vertex`'s own contract says the portable vertex shell represents ONE
    // live guest lane. Without a set of host invocations that IS the guest wave, a vertex
    // `any()` would answer a well-formed question about the wrong group -- so adding a
    // marker and a backend gate would not fix it, it would only make the wrong answer
    // exact-width. That is the blocker, not the absence of a helper.
    //
    // The helper survey below is secondary, and is recorded only so nobody spends time
    // re-checking it: none of the three existing reductions can serve the stage either.
    // `guest_wave_any` declares SC_Workgroup scratch, indexes linear_localid and executes
    // two workgroup barriers (compute-only); `native_wave_any` is gated on
    // `native_subgroup_size`, which is set ONLY by rdna2_recompile_compute.cpp and is
    // zero for every graphics stage; and `fragment_wave_any` pins
    // `fragment_required_subgroup_size`, which is a fragment-stage backend contract.
    // A vertex vote needs its own required-subgroup-size declaration plus backend
    // enforcement, and widening admission that way wants the wave-any census (#3464)
    // first -- an exact-width requirement that cannot be met makes the backend SKIP the
    // draw, so the cost is dropped geometry rather than a compile error.
    // Skip the vote when the guest's VCC is PROVABLY identical in every lane: `any(P)`
    // is `P` when P does not vary, so the reduction is pure cost -- and the cost is real,
    // because `fragment_wave_any` pins `fragment_required_subgroup_size` and a device that
    // cannot honour an exact 64-lane subgroup SKIPS THE DRAW. The three structured-route
    // sites apply the same escape; without it here the two routes would agree on WHETHER
    // to vote and disagree on when it can be skipped.
    //
    // WHY THE LIVE MARKER IS REQUIRED, and not just the static scan. RDNA2 ISA 3.9 defines
    // a compare as `VCC[n] = EXEC[n] & (test passed for thread n)` -- prosper implements
    // exactly that (`rdna2_emit_alu.cpp`, the `masked` term). So under a NARROWED EXEC the
    // result is `P ? EXEC : 0`: it takes EXEC's shape, and is therefore NOT wave-uniform
    // even when P is. Inactive lanes are forced to 0 rather than keeping stale bits --
    // the distinction matters because the stale-bit story would make this a data hazard,
    // whereas the real reason is simply that a narrowed EXEC is itself the non-uniformity.
    // Either way the static half alone would be unsound, which is why both are required.
    //
    // `emit_alu` sets the marker only for a compare that ran with EXEC not narrowed, so
    // the escape fires inside a dispatch case exactly when the guest has RESTORED EXEC
    // first -- `s_mov_b64 exec, -1`, the ordinary restore after a divergent region, which
    // clears `exec_narrowed`. `load_state` stamps `exec_narrowed = true` at case ENTRY
    // (a state-machine join may arrive on a narrowed edge), so a case that never restores
    // EXEC keeps voting. That is the conservative direction and it is the common one; the
    // escape is an optimisation for the restored case, not the default.
    //
    // `state.vcc != 0` is an extra term the structured sites do not carry. It guards a
    // specific miss: `load_state` does not restore `vcc_wave_uniform`, so a case that
    // never emitted its own compare would read 0 from BOTH sides, and `0 == 0` would skip
    // the vote on a VCC the case knows nothing about.
    //
    // It is DEFENSIVE rather than demonstrably load-bearing, and the distinction is
    // recorded because an earlier revision of this comment overstated it (#3595). Deleting
    // the term leaves the suite green, and I could not construct a program where it
    // changes the lowering: `load_state` sets `state.vcc = live_vcc ? load(vars.vcc) : 0`,
    // and a VCC branch is itself what makes VCC live -- so at a vccz terminator the value
    // is a real SSA id and the `== vcc_wave_uniform` term already fails on its own. Keep
    // the term (it costs nothing and fails closed), but do not describe it as proven.
    const bool vcc_branch = in.opcode <= 0x07;
    const bool wave_uniform_vcc = vcc_branch && state.vcc != 0 &&
                                  state.vcc == state.vcc_wave_uniform &&
                                  vcc_exit_is_wave_uniform(ins, in.pc);
    // The premise the vote rests on, stated so it can be falsified rather than
    // rediscovered: `OpGroupNonUniformAny` reduces over the invocations DYNAMICALLY ACTIVE
    // at the instruction -- here, the ones whose `vars.pc` selected this dispatch case --
    // which equals the guest wave only while the dispatcher stays in lockstep. This change
    // increases lockstep rather than reducing it, and ended lanes sit in `fallback`
    // contributing nothing, which equals contributing 0 to an `any()`. The native compute
    // arm has had the identical shape since before this change; the portable-compute
    // path, which does NOT assume lockstep, defers through WaveVoteService and reduces
    // from LDS, and is the model to copy if this premise ever fails.
    const uint32_t voted =
        (b.is_fragment && !wave_uniform_vcc) ? b.fragment_wave_any(lane_condition) : 0;
    const uint32_t condition_source = voted ? voted : lane_condition;
    return in.opcode == 0x06 || in.opcode == 0x08 ? b.logical_not(condition_source)
                                                  : condition_source;
}

// Refuses a branch whose condition this case cannot prove. `condition` is set when it is one scalar
// for the whole wave: an SCC branch, or a VCC branch on a number.
bool branch_condition_available(DispatchEmission& e, const RegState& state, const Rdna2Inst& in,
                                uint32_t& condition) {
    auto& b = e.b;
    const auto& validity = e.plan.validity;
    // A traversal reads its stack back from lanes of a register the program never loaded as a whole.
    // The console branches on whatever such a lane holds, so ADR 0038's retry may as well.
    const auto scc_is_genuine = [&] {
        return !validity.tracked || validity.at_pc.scc_branch.contains(in.pc) ||
               admit_arbitrary_placeholder_read(b, in.pc, ArbitraryPlaceholderRead::FreshMask,
                                                scalar_condition_roots(b, state, in.pc));
    };
    switch (in.opcode) {
        // A nonzero SSA id can still contain a missing slot's zero placeholder. Use the
        // current CFG MUST proof, including same-block writes; coarse loop/vote marks
        // alone cannot distinguish those placeholders from a genuinely refreshed SCC.
        case 0x04:
            if (!state.scc || !scc_is_genuine()) return reject_cfg(b, in.pc, "poisoned-scc");
            condition = b.logical_not(state.scc);
            break;   // s_cbranch_scc0
        case 0x05:
            if (!state.scc || !scc_is_genuine()) return reject_cfg(b, in.pc, "poisoned-scc");
            condition = state.scc;
            break;
        case 0x06:
        case 0x07:
            if (state.vcc) break;
            condition = vcc_number_is_nonzero(b, state);
            if (!condition) return reject_cfg(b, in.pc, "missing-vcc-mask");
            if (in.opcode == 0x06) condition = b.logical_not(condition);
            break;
        case 0x08:
        case 0x09:
            if (!state.exec) return reject_cfg(b, in.pc, "missing-exec-mask");
            break;
        default: return reject_cfg(b, in.pc, "branch-opcode");
    }
    return true;
}

// Where the branch finds VCC empty, VCC_LO is the number zero too, and compilers read it as one (The
// Blood of Dawnwalker 0x2b80aa3000 pc 2708 and 2756). The other way keeps what the word held.
void store_zero_vcc_word(DispatchEmission& e, uint32_t dispatch, uint32_t any, uint32_t when_zero,
                         uint32_t otherwise) {
    auto& b = e.b;
    const auto word = e.vars.sgprs.find(106);
    if (word == e.vars.sgprs.end()) return;
    b.store_function(word->second, b.sel(any, b.load_function(b.t_u32, word->second), e.zero));
    if (when_zero != otherwise)
        b.lost_scalars.dispatchers.back().cases[dispatch].settled.emplace_back(when_zero,
                                                                               word->second);
}

bool emit_conditional_branch(DispatchEmission& e, const CrossLaneServices& cross_lane,
                             const RegState& state, uint32_t dispatch, const Rdna2Inst& in) {
    auto& b = e.b;
    const auto& shape = e.plan.shape;
    const auto& blocks = e.plan.blocks;
    const auto& groups = e.plan.groups;
    uint32_t condition = 0;
    if (!branch_condition_available(e, state, in, condition)) return false;
    const uint32_t target = branch_target(in);
    const uint32_t fallthrough = in.pc + in.len_dwords;
    auto taken = blocks.block_for_pc.find(target), next = blocks.block_for_pc.find(fallthrough);
    const bool taken_kill = kill_exit_target(e, target);
    const bool taken_exit = taken_kill || (target > shape.end_pc && proven_exit_target(e, target));
    const bool next_exit = fallthrough > shape.end_pc && proven_exit_target(e, fallthrough);
    if ((!taken_exit && taken == blocks.block_for_pc.end()) ||
        (!next_exit && next == blocks.block_for_pc.end()))
        return reject_cfg(b, in.pc, "branch-target");
    if ((taken_exit || next_exit) && b.is_compute && !b.native_subgroup_size)
        return reject_cfg(b, in.pc, "portable-compute-exit");
    const uint32_t taken_dispatch = taken_exit ? 0 : groups.dispatch_for_block[taken->second];
    const uint32_t next_dispatch = next_exit ? 0 : groups.dispatch_for_block[next->second];
    if (taken_dispatch == UINT32_MAX || next_dispatch == UINT32_MAX)
        return reject_cfg(b, in.pc, "branch-target");
    auto route = [&](uint32_t branch_condition) {
        if (taken_kill) b.discard_unless(b.logical_not(branch_condition));
        if (taken_exit || next_exit) {
            const uint32_t remains_active =
                taken_exit ? b.logical_not(branch_condition) : branch_condition;
            b.store_function(e.vars.active, remains_active);
            b.store_function(e.vars.pc, b.uconst(taken_exit ? next_dispatch : taken_dispatch));
        } else {
            b.store_function(e.vars.pc, b.sel(branch_condition, b.uconst(taken_dispatch),
                                              b.uconst(next_dispatch)));
        }
    };
    if (condition) {
        route(condition);
    } else if (shape.graphics) {
        route(graphics_branch_condition(e, state, in));
    } else if (b.native_subgroup_size) {
        const uint32_t wave_any = b.native_wave_any(in.opcode <= 0x07 ? state.vcc : state.exec);
        const uint32_t wave_condition =
            in.opcode == 0x06 || in.opcode == 0x08 ? b.logical_not(wave_any) : wave_any;
        if (in.opcode <= 0x07 && keeps_zero_vcc_word(b))
            store_zero_vcc_word(e, dispatch, wave_any,
                                in.opcode == 0x06 ? taken_dispatch : next_dispatch,
                                in.opcode == 0x06 ? next_dispatch : taken_dispatch);
        route(wave_condition);
    } else {
        cross_lane.votes.publish_branch(e, in.opcode <= 0x07 ? state.vcc : state.exec,
                                        in.opcode == 0x06 || in.opcode == 0x08, taken_dispatch,
                                        next_dispatch);
    }
    return true;
}

}   // namespace

bool emit_case_exit(DispatchEmission& e, const CrossLaneServices& cross_lane, const RegState& state,
                    uint32_t dispatch, const BlockEnd& end) {
    auto& b = e.b;
    const auto& blocks = e.plan.blocks;
    if (end.service && end.kind != ServiceKind::Readfirstlane) {
        const auto& in = *end.service;
        return set_next(e, in.pc + in.len_dwords) ||
               reject_cfg(b, in.pc, successor_reject_reason(end.kind));
    }
    if (!end.terminator) {
        // READFIRSTLANE ends its block, so it also continues at the next block start.
        const uint32_t block = e.plan.groups.blocks[dispatch].back();
        const uint32_t hi =
            block + 1 < blocks.starts.size() ? blocks.starts[block + 1] : UINT32_MAX;
        return set_next(e, hi) || reject_cfg(b, blocks.starts[block], "fallthrough-successor");
    }
    const auto& in = *end.terminator;
    if (in.is_end || in.opcode == 0x12) {
        // Vulkan has no compute-stage trap instruction. Ending this dispatcher invocation is
        // the closest fail-closed model of s_trap when no guest trap handler is emulated; the
        // overwhelmingly common release-shader shape branches around the trap on valid data.
        b.store_function(e.vars.active, e.no);
        return true;
    }
    if (in.opcode == 0x02)
        return set_next(e, branch_target(in)) || reject_cfg(b, in.pc, "branch-successor");
    return emit_conditional_branch(e, cross_lane, state, dispatch, in);
}

}   // namespace prosper::gpu::dispatcher
