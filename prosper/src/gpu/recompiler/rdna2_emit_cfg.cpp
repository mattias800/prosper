#include "gpu/recompiler/rdna2_cfg_descriptor_sregs.hpp"
#include "gpu/recompiler/rdna2_relative_vgpr_source.hpp"
#include "gpu/recompiler/ir/cfg/exec_relation_consumer.hpp"
#include "gpu/recompiler/ir/cfg/structured_if_cursor.hpp"
// rdna2_emit_cfg.cpp — emit_body: chooses how a program's control flow is emitted, and holds the
// structured emitters. The CFG dispatcher lives in dispatcher/.
#include <atomic>
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include "gpu/recompiler/ir/cfg/structured_loop_cursor.hpp"
#include "gpu/recompiler/smem_x16_descriptor_proof.hpp"
#include "gpu/recompiler/fragment_packet_definedness.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"
#include "gpu/recompiler/ir/ops/vector_carry.hpp"
#include "gpu/diagnostics/diagnostic_selectors.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_trip_bound.hpp"
#include "gpu/recompiler/rdna2_reject_words.hpp"
#include "gpu/recompiler/rdna2_portable_mask_dispatch.hpp"
#include "gpu/recompiler/rdna2_counted_loop_guard.hpp"
#include "gpu/recompiler/rdna2_dead_wave_masks.hpp"
#include "gpu/recompiler/rdna2_exec_skip_region.hpp"
#include "gpu/recompiler/rdna2_lane_slot_carry.hpp"
#include "gpu/recompiler/rdna2_loop_vcc_carry.hpp"
#include "gpu/recompiler/rdna2_loop_exec_widening.hpp"
#include "gpu/recompiler/rdna2_loop_wave_scalar_route.hpp"
#include "gpu/recompiler/rdna2_mask_half_alias.hpp"
#include "gpu/recompiler/rdna2_barrier_mask_halves.hpp"
#include "gpu/recompiler/rdna2_spill_slot_domain.hpp"
#include "gpu/recompiler/rdna2_unresolved_operand.hpp"
#include "gpu/recompiler/rdna2_spilled_mask_halves.hpp"
#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_native_parameter_base.hpp"
#include "gpu/recompiler/rdna2_wave32_dispatch_words.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"
#include "gpu/recompiler/rdna2_copy_continuation.hpp"
#include "gpu/recompiler/rdna2_local_vcc_data.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_cf9200_contract.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_compute_contracts.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_packed_pointer.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_buffer_shadow.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_pointer_analysis.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <algorithm>
#include <bit>
#include <cstdarg>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_dpp_row_shr.hpp"
#include "gpu/recompiler/rdna2_dpp_row_ror8.hpp"
#include "gpu/recompiler/rdna2_compute_quad_init.hpp"
#include "gpu/recompiler/rdna2_dpp_quad_or.hpp"
#include "gpu/recompiler/fragment_loop_mask.hpp"
#include "gpu/recompiler/rdna2_entry_vcc.hpp"
#include "gpu/recompiler/rdna2_readlane_route.hpp"
#include "gpu/recompiler/rdna2_cfg_readfirstlane.hpp"
#include "gpu/recompiler/fragment_packet_mask_requirements.hpp"
#include "gpu/recompiler/rdna2_structured_mask_reductions.hpp"
#include "gpu/recompiler/rdna2_structured_saved_masks.hpp"
#include "gpu/recompiler/ir/cfg/dispatch_blocks.hpp"
#include "gpu/recompiler/ir/cfg/service_census.hpp"
#include "gpu/recompiler/diagnostics_enabled.hpp"
#include "gpu/recompiler/structured/regions.hpp"

namespace prosper::gpu {

// Emit the instruction body (shared by every stage). Handles a single recognized COUNTED loop as a real
// structured SPIR-V loop (OpLoopMerge + OpPhi for loop-carried registers); loop-FREE streams walk straight
// through, byte-identical to the pre-loop-feature behavior. `exp_fn` handles an EXP instruction per stage
// (compute: reject; fragment: MRT color; vertex: POS/PARAM). Returns false if any instruction is
// unsupported. allow_exec_update / allow_smem match the stage's emit_alu flags.
bool emit_body(SpirvCompute& b, RegState& rs, const std::vector<Rdna2Inst>& ins,
               const std::unordered_set<uint32_t>& safe, const ShaderResourceTable* rt,
               bool allow_exec_update, bool allow_smem,
               const std::function<bool(RegState&, const Rdna2Inst&)>& exp_fn,
               const uint32_t* code, size_t dwords,
               const std::unordered_set<uint32_t>* inherited_dead_masks,
               bool allow_cfg_dispatcher,
               uint32_t initial_dispatch_active,
               bool force_barrier_phases,
               bool force_lds_fminmax_dispatcher) {
    if (!native_parameter_base_region(b, ins)) return false;
    // code/dwords: raw stream for forward-if target checks; inherited_dead_masks keeps
    // whole-shader liveness valid when a barrier-separated body is compiled in phases.
    ir::cfg::ExecRelationScope exec_relations(b);
    prepare_ngg_row_source_proof(b, rs, ins);
    SavedMaskCopyBodyScope copy_scope(b, rs, ins, code, dwords, initial_dispatch_active);
    PortableMaskHalfBodyScope half_scope(b, rs, ins);
    rs.max_vgpr = std::max(rs.max_vgpr, allocated_vgpr_max(ins, b.compute_allocated_vgprs));
    if (!b.cselect_b64_low_only_analysis_done) {
        b.cselect_b64_low_only_pcs = proven_cselect_b64_low_only_pcs(ins);
        b.cselect_b64_low_only_analysis_done = true;
    }
    if (!b.vcc_b32_low_only_analysis_done) {
        b.vcc_b32_low_only_pcs = proven_wave64_vcc_b32_low_only_pcs(ins);
        b.vcc_b32_low_only_analysis_done = true;
    }
    b.vcc_local_scalar_write_pcs = proven_local_vcc_scalar_write_pcs(ins);
    if (!b.structured_wave64_mask_reduction_analysis_done) {
        b.structured_wave64_mask_reduction_pcs =
            proven_structured_wave64_mask_reduction_pcs(ins);
        b.structured_wave64_mask_reduction_analysis_done = true;
    }
    if (!rs.smem_x16_descriptor_analysis_done) {
        rs.smem_x16_descriptor_loads = proven_smem_x16_descriptor_loads(ins, rt, b.wave_size);
        rs.smem_x16_descriptor_analysis_done = true;
    }
    seed_smem_pointer_provenance(rs, ins);
    if (!rs.smem_x2_descriptor_fragment_analysis_done) {
        rs.smem_x2_descriptor_fragment_loads =
            proven_smem_x2_descriptor_fragment_loads(ins, rt, b.wave_size);
        rs.smem_x2_descriptor_fragment_analysis_done = true;
    }
    // Fold PC-relative embedded-table loads (s_getpc_b64-built V#s) before the walk — emit_alu's
    // SMEM/MUBUF/SOP1 handlers consult the proven table maps (#273/#1054).
    if (code) {
        PcrelTables tables = detect_pcrel_tables(ins, code, dwords);
        rs.mubuf_pcrel_tables = std::move(tables.mubuf);
        rs.smem_pcrel_tables = std::move(tables.smem);
        rs.mtbuf_pcrel_tables = std::move(tables.mtbuf);
    }
    if (b.is_compute && b.compute_allocated_vgprs &&
        allocated_relative_write_needs_dispatcher(ins)) {
        // Relative reads observe padding words outside the static structured-join inventory.
        // Retain normal body proofs above; the dispatcher carries the full declared bank.
        if (!allow_cfg_dispatcher) return false;
        return emit_cfg_state_machine(b, rs, ins, safe, rt, allow_exec_update, allow_smem, exp_fn,
                                      code, dwords, initial_dispatch_active,
                                      force_lds_fminmax_dispatcher);
    }
    if (b.is_compute && std::any_of(ins.begin(), ins.end(), compute_dpp_quad_or)) {
        if (!allow_cfg_dispatcher || std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
                return in.fmt == Rdna2Format::SOPP && in.opcode == 0x0au;
            }))
            return false;
        return emit_cfg_state_machine(b, rs, ins, safe, rt, allow_exec_update, allow_smem, exp_fn,
                                      code, dwords, initial_dispatch_active);
    }
    std::unordered_set<uint32_t> local_dead_masks;
    if (!inherited_dead_masks) local_dead_masks = dead_wave_mask_writes(ins);
    const std::unordered_set<uint32_t>& dead_masks = inherited_dead_masks
        ? *inherited_dead_masks : local_dead_masks;
    const structured::BodyRequest request{ins,
                                          safe,
                                          rt,
                                          allow_exec_update,
                                          allow_smem,
                                          exp_fn,
                                          code,
                                          dwords,
                                          dead_masks,
                                          allow_cfg_dispatcher,
                                          initial_dispatch_active,
                                          force_barrier_phases,
                                          force_lds_fminmax_dispatcher};
    const auto services = structured::find_dispatcher_services(b, ins);
    if (b.is_compute) {
        const BarrierPhasedCompute phased = analyze_barrier_phased_compute(ins);
        if (phased.found &&
            (phased.guarded || initial_dispatch_active || force_barrier_phases || services.any())) {
            NativeBarrierHalfProof barrier_halves(b, ins, code, dwords, phased.guarded,
                                                  initial_dispatch_active);
            return structured::emit_barrier_phases(
                b, rs, request, phased, services, [&](size_t begin, size_t end) {
                    return copy_scope.emit_barrier_phase(
                        begin, end, safe, rt, allow_exec_update, allow_smem, exp_fn,
                        initial_dispatch_active, force_lds_fminmax_dispatcher, &barrier_halves);
                });
        }
    }
    if (force_lds_fminmax_dispatcher)
        return structured::dispatch_body(b, rs, request, /*synchronize_lds_fminmax=*/true);
    if (allow_cfg_dispatcher && services.any() &&
        std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) { return in.is_end; })) {
        // Do this before the counted-loop prefix can narrow EXEC: portable wave services need
        // a common host barrier site, not an invocation-local structured loop body.
        if (std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
                return in.fmt == Rdna2Format::SOPP && in.opcode == 0x0a;
            })) {
            log_recompile_diagnostic(b.diagnostic, "compute-cfg-reject", "terminal",
                "reason=portable-wave-service-dispatcher-unsafe guest-barrier=1");
            return false;
        }
        return structured::dispatch_body(b, rs, request);
    }
    structured::RangeEmitter walk{b, rs, request, safe};
    const auto loop_policy =
        ir::cfg::structured_loop_policy(b.is_compute, b.is_fragment, &safe, code, dwords);
    const auto placement = ir::cfg::place_state(ins, loop_policy);   // step 6: the join phi sets
    const CountedLoop L =
        ir::cfg::counted_loop_record(ins, detect_counted_loop(ins), loop_policy).loop;
    const auto emit_postlude = [&](uint32_t exit_pc, const std::unordered_set<uint32_t>& proven) {
        return copy_scope.emit_counted_postlude(exit_pc, proven, rt, allow_exec_update, allow_smem,
                                                exp_fn);
    };
    if (const auto counted = structured::emit_counted_loop_route(walk, L, placement, emit_postlude);
        counted != structured::RouteResult::NotTaken)
        return counted == structured::RouteResult::Emitted;
    // EXEC/VCC/SCC-exit loops (#273/#615/#1554) and structured scalar IFs: SPIR-V loops with
    // header phis. Fragment conditions are wave64 votes; vertex and guarded compute per lane.
    std::vector<DivLoop> Ls = detect_divergent_loops(ins, safe, b.is_fragment, b.diagnostic);
    if (b.is_compute) {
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
        bool compute_ok = !Ls.empty();
        const BarrierPhasedCompute phased = analyze_barrier_phased_compute(ins);
        auto has_stable_post_barrier_lds_reads = [&](const DivLoop& loop) {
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
            if (phase_begin == ins.size() ||
                (phase_end < ins.size() && loop.exit_pc > ins[phase_end].pc))
                return false;
            // This narrow exception is read-only for the COMPLETE phase. A preceding proved
            // top-level barrier publishes earlier LDS initialization; with no later LDS write,
            // atomic, GDS access, or other DS opcode, each per-lane loop may repeat its own
            // ordinary DS_READ_B32 without introducing visibility or synchronization edges.
            for (size_t i = phase_begin; i < phase_end; ++i)
                if (ins[i].fmt == Rdna2Format::DS && (ins[i].opcode != 0x36 || ins[i].ds_gds))
                    return false;
            for (const auto& read : ins) {
                if (read.pc < loop.header_pc || read.pc >= loop.backedge_pc ||
                    read.fmt != Rdna2Format::DS)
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
        };
        for (const auto& L : Ls) {
            if (!compute_ok) break;
            if (phased.found && L.condition == DivLoop::Condition::Exec)
                compute_ok = loop_widening_exec_pc(ins, L) < 0;
            if (!compute_ok) break;
            const bool stable_post_barrier_reads = has_stable_post_barrier_lds_reads(L);
            for (const auto& in : ins) {
                if (in.is_end || in.pc >= L.exit_pc) break;
                if (in.pc < L.header_pc) continue;
                const bool ds_wave_collective =
                    in.fmt == Rdna2Format::DS &&
                    (in.opcode == 0x35 || in.opcode == 0x3d || in.opcode == 0x3e ||
                     in.opcode == kDsOpcodeBpermuteB32);
                // SCC is architectural scalar control, so an SCC loop executes ordinary LDS
                // effects uniformly within each guest wave just like the existing CountedLoop
                // path. EXEC/VCC loops retain their per-invocation approximation: only ordinary
                // read-only LDS in the proved stable post-barrier phase above is safe. Cross-lane
                // DS collectives, writes/atomics, MBCNT, and a guest barrier remain unavailable.
                const bool stable_lds_read = stable_post_barrier_reads &&
                                             in.fmt == Rdna2Format::DS && in.opcode == 0x36 &&
                                             !in.ds_gds;
                if ((in.fmt == Rdna2Format::DS &&
                     ((L.condition != DivLoop::Condition::Scc && !stable_lds_read) ||
                      ds_wave_collective)) ||
                    (in.fmt == Rdna2Format::SOPP && in.opcode == 0x0a) ||
                    (in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x365 || in.opcode == 0x366))) {
                    compute_ok = false;
                    break;
                }
            }
            // Observation only: the later loop-contract check rejects unsafe scalar live-out.
            // This optional trace inventories the scalar reads without granting any authority.
            if (compute_ok && L.condition == DivLoop::Condition::Exec && diagnostics_enabled()) {
                std::set<int> lv, lsr;
                loop_written_regs(ins, L.header_pc, L.backedge_pc, lv, lsr);
                for (const auto& in : ins) {
                    if (in.is_end) break;
                    if (in.pc < L.exit_pc) continue;
                    for (uint32_t oi = 0; oi < in.n_src; ++oi)
                        if (in.src[oi].kind == OperandKind::SGPR &&
                            lsr.count((int)in.src[oi].value))
                            fprintf(
                                stderr,
                                "[compute-exec-loop] post-loop read of loop-advanced s%u at pc=%u "
                                "(per-invocation value; wave max-trip on hardware)\n",
                                (unsigned)in.src[oi].value, in.pc);
                }
            }
        }
        if (!compute_ok)
            Ls.clear();   // unchanged behavior: the branch reaches emit_alu -> loud reject
    }
    bool cf_rejected = false;
    const std::vector<ForwardIf> Fs =
        detect_forward_ifs(ins, /*allow_vcc*/ !b.is_compute, code, dwords, &safe,
                           Ls.empty() ? nullptr : &Ls, &cf_rejected,
                           /*compute_wave_branches*/ b.is_compute, b.diagnostic);

    // UE4's volume-lighting kernels combine nested EXEC loops with a backward VCC vote loop.
    // That shape is intentionally outside the narrow pattern structurizer above. Use the
    // dispatcher fallback only when there is unmistakably complex compute control flow and the
    // body is free of operations whose workgroup-uniform placement the dispatcher cannot prove.
    // Raw DS operations are wave-local memory effects and are valid in a case. Guest barriers
    // remain unsupported; MBCNT is hoisted into the dispatcher's uniform synchronized phase.
    // Existing straight-line, single-if, and recognized single-loop shaders keep their old path.
    size_t cfg_branches = 0;
    const bool graphics_cfg = b.is_fragment || b.is_vertex;
    bool cfg_has_backedge = false, cfg_dispatch_safe = b.is_compute || graphics_cfg;
    for (const auto& in : ins) {
        if (in.is_end) break;
        if (in.fmt == Rdna2Format::SOPP && in.opcode == 0x0a) cfg_dispatch_safe = false;
        if (in.fmt == Rdna2Format::SOPP && in.opcode >= 0x02 && in.opcode <= 0x09 &&
            in.opcode != 0x03) {
            ++cfg_branches;
            if (branch_target(in) <= in.pc) cfg_has_backedge = true;
        }
    }
    // A lone exit + back-edge is the ordinary single-loop shape. Keep rejecting it when its
    // wave-uniformity proof fails; the dispatcher is reserved for genuinely nested/multi-branch CFGs.
    // The fallback is equally valid for an acyclic branch tree: Astro Bot's screen-space kernels
    // contain several nested forward EXEC/SCC early-outs but no back-edge. Requiring a back-edge
    // left those valid CFGs in the straight-line path, where their first branch rejected.
    const bool complex_compute_cfg = b.is_compute && cfg_dispatch_safe && cfg_branches > 2;
    const bool complex_graphics_cfg = graphics_cfg && cfg_dispatch_safe && cfg_branches > 2;
    const bool exact_compute_wave_cfg =
        b.is_compute && std::any_of(Fs.begin(), Fs.end(), [](const ForwardIf& branch) {
            return branch.on_exec || branch.on_vcc;
        });
    // A structured shader may contain top-level guest-wave branches and workgroup-uniform barriers
    // between those regions (DOLL's title grading kernel and UE4's barrier-separated reductions).
    // The generic CFG dispatcher cannot contain guest barriers, but routing the entire shader there
    // is unnecessary: reduce each top-level branch with exact 32/64-lane scratch votes and retain the
    // structured emitter. Loops are not required; a sequence of forward top-level reductions has the
    // same safety argument. Neither a vote nor a guest barrier may be nested in a varying region.
    auto top_level_pc = [&](uint32_t pc) {
        for (const auto& parent : Fs) {
            // A proved workgroup-uniform region is entered or skipped by EVERY invocation of the
            // workgroup together (#1554), so it does not make a nested barrier or scratch vote
            // divergent. Only genuinely per-wave regions hide their contents from this test.
            if (parent.uniform_workgroup) continue;
            const uint32_t parent_end = parent.has_else ? parent.merge_pc : parent.target_pc;
            if (parent.branch_pc < pc && pc < parent_end) return false;
        }
        for (const auto& loop : Ls)
            if (pc >= loop.header_pc && pc <= loop.backedge_pc) return false;
        return true;
    };
    const bool barriers_are_top_level =
        std::all_of(ins.begin(), ins.end(), [&](const Rdna2Inst& in) {
            return in.fmt != Rdna2Format::SOPP || in.opcode != 0x0a || top_level_pc(in.pc);
        });
    const bool structured_has_cross_lane_mbcnt =
        std::any_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
            return in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x365 || in.opcode == 0x366) &&
                   !(in.src[0].kind == OperandKind::InlineInt && in.src[0].value == -1);
        });
    const bool structured_wave_forward_ifs_ok =
        std::all_of(Fs.begin(), Fs.end(), [&](const ForwardIf& branch) {
            // An exact native guest-size subgroup performs the vote without synthesized
            // workgroup barriers, so nested wave branches are safe. Portable scratch votes
            // must remain top-level so every workgroup invocation reaches their barriers.
            return (!branch.on_exec && !branch.on_vcc) || b.native_subgroup_size ||
                   top_level_pc(branch.branch_pc);
        });
    const bool structured_compute_wave_cfg =
        exact_compute_wave_cfg && !cf_rejected && barriers_are_top_level &&
        !structured_has_cross_lane_mbcnt && structured_wave_forward_ifs_ok;
    // PROSPER_DBG: name WHICH conjunct denied structured wave emission, and what that
    // actually costs THIS stream.
    //
    // When `exact_compute_wave_cfg` holds and this conjunction does not, the stream loses
    // structured wave emission. What happens instead is NOT one outcome, and an earlier revision
    // of this reporter asserted the loop-emulating one unconditionally. That was wrong in a way
    // worth recording, because the wrong case is not a corner:
    //
    //   `barriers_are_top_level == false` requires a barrier inside a ForwardIf/DivLoop region.
    //   Any barrier before `is_end` also clears `cfg_dispatch_safe`, so the gate below always
    //   takes its `!cfg_dispatch_safe` arm -- and `analyze_barrier_phased_compute` marks a
    //   branch that crosses a barrier invalid, so the phased retry does not fire either and the
    //   shader is REJECTED OUTRIGHT. A line claiming "emulates loops" would then describe loop
    //   emulation for a program that emitted no SPIR-V at all.
    //
    // The census that accompanied that revision could not have caught it: the conjuncts it
    // measured were the two that leave `cfg_dispatch_safe` alone, so every sampled line landed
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
    if (b.is_compute && exact_compute_wave_cfg && !structured_compute_wave_cfg &&
        recompile_diagnostic_verbose(b.diagnostic.program_address) &&
        b.diagnostic.program_address != 0) {
        const char* outcome =
            !allow_cfg_dispatcher
                ? "dispatcher withheld for this sub-stream; emission continues here"
                : (!cfg_dispatch_safe
                       ? "dispatcher unsafe (guest barrier): phased retry, else the whole "
                         "program is rejected and emits nothing"
                       : "stream goes to the CFG dispatcher, which emulates loops");
        const std::pair<const char*, bool> conjuncts[] = {
            {"cf-rejected", !cf_rejected},
            {"barrier-not-top-level", barriers_are_top_level},
            {"cross-lane-mbcnt", !structured_has_cross_lane_mbcnt},
            {"nested-wave-forward-if", structured_wave_forward_ifs_ok},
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
    if (b.is_compute && cfg_branches && recompile_diagnostic_verbose(b.diagnostic.program_address))
        std::fprintf(stderr,
                     "[compute-cfg] branches=%zu backedge=%d dispatch_safe=%d complex=%d "
                     "structured_ifs=%zu loops=%zu cf_rejected=%d exact_wave=%d "
                     "structured_wave=%d local=%u wave=%u\n",
                     cfg_branches, cfg_has_backedge, cfg_dispatch_safe, complex_compute_cfg,
                     Fs.size(), Ls.size(), cf_rejected, exact_compute_wave_cfg,
                     structured_compute_wave_cfg, b.local_count, b.wave_size);
    if (graphics_cfg && cfg_branches && recompile_diagnostic_verbose(b.diagnostic.program_address))
        std::fprintf(stderr,
                     "[graphics-cfg] stage=%s branches=%zu backedge=%d complex=%d "
                     "structured_ifs=%zu loops=%zu cf_rejected=%d\n",
                     b.is_fragment ? "fragment" : "vertex", cfg_branches, cfg_has_backedge,
                     complex_graphics_cfg, Fs.size(), Ls.size(), cf_rejected);
    if (allow_cfg_dispatcher && exact_compute_wave_cfg && !structured_compute_wave_cfg) {
        // Native Vulkan subgroup widths may be 8/16/32 while the guest wave is 32/64. A native
        // subgroupAny would let different pieces of one guest wave take different scalar edges.
        // The dispatcher performs the reduction through Workgroup scratch and synchronized common
        // phases. Top-level wave branches use the compact structured reduction above even without
        // a guest barrier; nested wave branches still need this dispatcher. If a guest barrier
        // makes that transformation unsafe, reject rather than silently changing the branch domain.
        if (!cfg_dispatch_safe) {
            const BarrierPhasedCompute phased = analyze_barrier_phased_compute(ins);
            if (phased.found && !phased.guarded)
                return structured::retry_in_barrier_phases(b, rs, request);
            log_recompile_diagnostic(b.diagnostic, "compute-cfg-reject", "terminal",
                                     "reason=exact-wave-dispatcher-unsafe guest-barrier=1");
            return false;
        }
        if (!structured::dispatch_body(b, rs, request)) return false;
        return true;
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
    auto try_cfg_dispatcher = [&]() -> int {   // 1 = emitted, 0 = clean reject, -1 = partial
        const size_t checkpoint = b.code.size();
        if (structured::dispatch_body(b, rs, request)) return 1;
        if (b.code.size() == checkpoint) return 0;
        if (diagnostics_enabled())
            std::fprintf(stderr,
                         "[cfg-dispatcher-partial] rejected after emitting %zu words; failing the "
                         "shader instead of shipping a half-written dispatcher\n",
                         b.code.size() - checkpoint);
        return -1;
    };
    const bool portable_compute_dpp_ror8 =
        b.is_compute && !b.native_subgroup_size &&
        std::any_of(ins.begin(), ins.end(),
                    [](const Rdna2Inst& in) { return dpp_row_ror8_op(in) != DppRowRor8Op::None; });
    if (allow_cfg_dispatcher && portable_compute_dpp_ror8) {
        // The generic straight-line/structured emitter can use ROW_ROR only when the backend
        // guarantees one exact native guest wave. Otherwise the complete program must enter the
        // synchronized dispatcher so every invocation reaches both scratch barriers uniformly.
        if (!cfg_dispatch_safe) {
            log_recompile_diagnostic(
                b.diagnostic, "compute-cfg-reject", "terminal",
                "reason=portable-dpp-row-ror8-dispatcher-unsafe guest-barrier=1");
            return false;
        }
        const int emitted = try_cfg_dispatcher();
        if (emitted > 0) return true;
        return false;
    }
    const bool portable_compute_cfg_readlane = b.is_compute && !b.native_subgroup_size &&
                                               (!Fs.empty() || !Ls.empty()) &&
                                               has_ordinary_cfg_readlane(ins);
    if (allow_cfg_dispatcher && portable_compute_cfg_readlane) {
        if (!cfg_dispatch_safe) {
            if (!initial_dispatch_active && !force_barrier_phases &&
                can_retry_readlane_barrier_phases(ins, rs))
                return structured::retry_in_barrier_phases(b, rs, request);
            log_recompile_diagnostic(b.diagnostic, "compute-cfg-reject", "terminal",
                                     "reason=portable-readlane-dispatcher-unsafe guest-barrier=1");
            return false;
        }
        const int emitted = try_cfg_dispatcher();
        if (emitted > 0) return true;
        return false;
    }
    if (allow_cfg_dispatcher && complex_compute_cfg && (cf_rejected || Ls.empty())) {
        const int emitted = try_cfg_dispatcher();
        if (emitted > 0) return true;
        if (emitted < 0) return false;
    }
    // The same complex compute CFG, blocked from the dispatcher ONLY by guest barriers (#2952).
    // `complex_compute_cfg` requires `cfg_dispatch_safe`, and any S_BARRIER clears that, because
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
    // is already taken at emit_body's entry. Transactional like try_cfg_dispatcher: a clean
    // decline leaves the stream to the paths below.
    // CONFIDENCE: HIGH that the phase split is sound (it is the proof the exact-wave arm relies
    // on); MED on scope -- every shape this admits was previously rejected outright, so the
    // change can only add compiled programs, never re-route one that already compiled.
    if (allow_cfg_dispatcher && b.is_compute && !cfg_dispatch_safe && cfg_branches > 2 &&
        cf_rejected && !force_barrier_phases && initial_dispatch_active == 0) {
        const BarrierPhasedCompute phased = analyze_barrier_phased_compute(ins);
        if (phased.found && !phased.guarded) {
            const size_t checkpoint = b.code.size();
            if (structured::retry_in_barrier_phases(b, rs, request)) return true;
            if (b.code.size() != checkpoint) return false;
        }
    }
    // In graphics, the SPIR-V invocation already represents one guest lane. Complex reducible
    // control flow therefore needs no workgroup vote: the dispatcher selects the next block from
    // this pixel/vertex's SCC, VCC, or EXEC bit. Keep ordinary structured shaders on their compact
    // SSA path and use the Function-variable fallback only after the narrow structurizer rejects.
    // Only one of these two blocks can run: complex_compute_cfg requires b.is_compute and
    // complex_graphics_cfg requires graphics_cfg (b.is_fragment || b.is_vertex), and a module is
    // one or the other. That exclusivity is what makes a clean reject (0) from the compute block
    // safe to fall through — it reaches this block only in a stage that cannot enter it. If the
    // stage predicates above ever stop being disjoint, this second attempt would run against
    // builder state the first had already touched, and the checkpoint would no longer describe an
    // untouched buffer.
    if (allow_cfg_dispatcher && complex_graphics_cfg && cf_rejected) {
        const int emitted = try_cfg_dispatcher();
        if (emitted > 0) return true;
        if (emitted < 0) return false;
    }
    if (cf_rejected)
        Ls.clear();   // unmodeled CF somewhere: fall through to straight-line (loud reject)
    if (Fs.empty() && Ls.empty()) {
        walk.wave_ok =
            true;   // straight-line: barriers are wave-uniform, so cross-lane mbcnt is safe here
        if (!walk.emit(0, UINT32_MAX))
            return false;   // loop-free: straight-line, unchanged behavior
        return true;
    }
    structured::find_fragment_mask_seeds(walk, Ls);
    structured::RegionEmitter regions(walk, placement, Fs, Ls, loop_policy, cf_rejected,
                                      structured_compute_wave_cfg);
    return regions.emit_program();
}

namespace {

// A no-GS NGG program is split into two machine-code allocations by the guest compiler: the
// logical vertex producer writes one compact per-vertex LDS record, then a compiler-generated NGG
// wrapper culls/compacts primitives and exports fields from that record.  Vulkan's vertex stage
// already launches exactly the logical draw vertices and performs primitive assembly itself.  When
// both sides of this ABI can be proven from the machine code, execute only the producer and export
// the same LDS fields directly.  This avoids pretending that Function-private LDS can communicate
// between independent Vulkan vertex invocations.

} // namespace

}   // namespace prosper::gpu
