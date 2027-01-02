#include "gpu/recompiler/instructions_in.hpp"
#include "gpu/recompiler/rdna2_wave32_dispatch_words.hpp"
#include "gpu/recompiler/rdna2_wave32_spill_words.hpp"
#include "gpu/recompiler/compute_dispatch_launch.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/rdna2_guest_word_validity.hpp"
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>
namespace prosper::gpu {
namespace {
// Whether control arrives at `successor` from this branch only while VCC is zero.
bool edge_has_zero_vcc(const Rdna2Inst& branch, uint32_t successor) {
    if (branch.fmt != Rdna2Format::SOPP || (branch.opcode != 0x06 && branch.opcode != 0x07))
        return false;
    const uint32_t target = branch_target(branch);
    const uint32_t next = branch.pc + branch.len_dwords;
    return target != next && successor == (branch.opcode == 0x06 ? target : next);
}
bool native_wave32_vote_launch(const SpirvCompute& b) {
    const auto& launch = b.guest_compute_launch;
    if (!b.is_compute || b.is_fragment || b.is_vertex || b.is_fragment_packet() ||
        b.ngg_workgroup_shell || b.ngg_one_lane || b.wave_size != 32 ||
        b.native_subgroup_size != 32 || b.guest_stage != GuestShaderStage::Compute ||
        b.physical_domain != PhysicalExecutionDomain::Workgroup ||
        launch.wave_size != b.wave_size || launch.local != b.guest_local_size ||
        !compute_launch_has_complete_local_groups(launch))
        return false;
    const uint64_t count = uint64_t{launch.local[0]} * launch.local[1] * launch.local[2];
    return count >= 32 && count % 32 == 0 && count == b.local_count;
}
} // namespace
Wave32DispatchWords::Wave32DispatchWords(std::size_t count)
    : masks(count), ambiguous(count), pairs(count), ambiguous_pairs(count), scalar_words(count),
      reachable(count, false), scalar_scc(count, false), data_slots(count), mask_slots(count),
      untyped_reloads(count) {}
bool keeps_zero_vcc_word(const SpirvCompute& b) {
    return b.is_compute && !b.is_fragment && b.wave_size == 32 && b.native_subgroup_size == 32;
}

bool analyze_wave32_dispatch_words(
    const SpirvCompute& b, const std::vector<Rdna2Inst>& ins, const RegState& initial,
    const std::vector<uint32_t>& starts, const std::vector<std::vector<uint32_t>>& successors,
    const std::set<int>& direct_descriptor_sregs, Wave32DispatchWords& words,
    std::set<int>& static_mask_keys, std::unordered_set<uint32_t>& proven_pair_compares,
    const std::function<std::array<int, 2>(const Rdna2Inst&)>& pair_compare_sources,
    const std::unordered_set<uint32_t>& native_mask_scc_vote_pcs, const GuestWordValidity* guest) {
    auto& b32_mask_in = words.masks;
    auto& b32_mask_ambiguous_in = words.ambiguous;
    auto& b64_mask_in = words.pairs;
    auto& b64_mask_ambiguous_in = words.ambiguous_pairs;
    auto& b32_mask_reachable = words.reachable;
    const bool proven_wave32_masks =
        b.allow_b32_masks && (b.is_fragment || (b.is_compute && b.wave_size == 32));
    const bool compute_scalar_vcc_bridge = allows_compute_scalar_vcc_bridge(b);
    const int max_vgpr = shader_max_vgpr(ins);
    const bool track_words = (b.is_compute || b.is_fragment) && b.wave_size == 32;
    const bool complete_native_vote_launch = native_wave32_vote_launch(b);
    if (b.allow_b32_masks && !starts.empty()) {
        b32_mask_in.front().insert(initial.sreg_bool_b32.begin(), initial.sreg_bool_b32.end());
        for (const auto& mask : initial.sreg_bool) {
            if (!initial.sreg_bool_b32.contains(mask.first) && mask.first != 106 &&
                mask.first != 107)
                b64_mask_in.front().insert(mask.first);
        }
        // `vcc` is the implicit VCC_LO mask even when no instruction has needed an explicit
        // sreg_bool[106] alias yet. Preserve that valid entry lifetime in the same physical-domain
        // analysis as explicit Wave32 masks. A zero SSA id instead means the caller currently has
        // ordinary scalar data in the VCC words, so it deliberately does not seed the mask domain.
        if (initial.vcc) b32_mask_in.front().insert(106);
        if (track_words) {
            for (const auto& value : initial.sreg) words.scalar_words.front().insert(value.first);
            for (const auto& value : initial.sreg_input)
                words.scalar_words.front().insert(value.first);
            words.scalar_words.front().insert(direct_descriptor_sregs.begin(),
                                              direct_descriptor_sregs.end());
            words.scalar_scc.front() = initial.scc && !initial.scc_merge_placeholder;
        }
        b32_mask_reachable.front() = true;
        // VCC_LO holds a number: it was written as one, or the branch taken proved it empty.
        std::vector<bool> vcc_number_in(starts.size());
        vcc_number_in.front() = track_words && !initial.vcc && initial.sreg.contains(106);
        auto implicit_vcc_mask_source = [](const Rdna2Inst& in) -> int {
            if (in.fmt == Rdna2Format::SOPP && (in.opcode == 0x06 || in.opcode == 0x07))
                return 106;   // s_cbranch_vccz/nz
            if (in.fmt == Rdna2Format::VOP2 &&
                (in.opcode == 0x01 || (in.opcode >= 0x28 && in.opcode <= 0x2a)))
                return 106;   // e32 cndmask and carry-in/out forms use implicit VCC
            if (in.fmt == Rdna2Format::VOP3 &&
                (in.opcode == 0x101 || (in.opcode >= 0x128 && in.opcode <= 0x12a))) {
                const Operand& mask = in.src[2];
                if ((mask.kind == OperandKind::SGPR || mask.kind == OperandKind::Special) &&
                    (mask.value == 106 || mask.value == 107))
                    return mask.value;
            }
            if (in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x365 || in.opcode == 0x366)) {
                const Operand& mask = in.src[0];
                if ((mask.kind == OperandKind::SGPR || mask.kind == OperandKind::Special) &&
                    (mask.value == 106 || mask.value == 107))
                    return mask.value;
            }
            return -1;
        };
        std::vector<uint32_t> pending{0};
        while (!pending.empty()) {
            const uint32_t block = pending.back();
            pending.pop_back();
            std::set<int> masks = b32_mask_in[block];
            std::set<int> ambiguous = b32_mask_ambiguous_in[block];
            std::set<int> b64_masks = b64_mask_in[block];
            std::set<int> b64_ambiguous = b64_mask_ambiguous_in[block];
            auto scalar_words = words.scalar_words[block];
            bool vcc_number = vcc_number_in[block];
            SpillWords spills{words.data_slots[block], words.mask_slots[block],
                              words.untyped_reloads[block]};
            bool scalar_scc = words.scalar_scc[block];
            const uint32_t lo = starts[block];
            const uint32_t hi = block + 1 < starts.size() ? starts[block + 1] : UINT32_MAX;
            const Rdna2Inst* last = nullptr;
            for (const auto& in : instructions_in(ins, lo, hi)) {
                if (in.is_end) continue;
                last = &in;

                // Snapshot actual consumed word domains before an overlapping destination write.
                std::set<int> source_words;
                bool definite_scc = false;
                if (track_words) {
                    source_words = scalar_words;
                    source_words.insert(masks.begin(), masks.end());
                    for (int pair : b64_masks) {
                        source_words.insert(pair);
                        source_words.insert(pair + 1);
                    }
                    definite_scc = scalar_scc && guest->defined(in, kSccOperand);
                    if (scalar_read_not_kept(in,
                                             {.scalar_words = source_words,
                                              .pair_masks = b64_masks,
                                              .scc = scalar_scc},
                                             *guest, 32) >= 0)
                        return dispatcher::reject_cfg(b, in.pc, "defined-word-not-kept");
                    if (in.fmt == Rdna2Format::SOPP && (in.opcode == 4 || in.opcode == 5)) {
                        if (definite_scc)
                            words.scalar_scc_branches.insert(in.pc);
                        else
                            words.scalar_scc_branches.erase(in.pc);
                    }
                }
                const auto compare_sources = pair_compare_sources(in);
                if (compare_sources[0] >= 0) {
                    const bool proven = b64_masks.contains(compare_sources[0]) &&
                                        b64_masks.contains(compare_sources[1]) &&
                                        !b64_ambiguous.contains(compare_sources[0]) &&
                                        !b64_ambiguous.contains(compare_sources[1]);
                    if (proven)
                        proven_pair_compares.insert(in.pc);
                    else
                        proven_pair_compares.erase(in.pc);
                }

                const auto is_data = [&](int reg) {
                    const auto pair = [&](const std::set<int>& pairs) {
                        return pairs.contains(reg) || pairs.contains(reg - 1);
                    };
                    return scalar_words.contains(reg) && !masks.contains(reg) &&
                           !ambiguous.contains(reg) && !pair(b64_masks) && !pair(b64_ambiguous);
                };
                // V_MBCNT of a word that is a number: Marvel's Wolverine 0x11d0369e00 builds a mask
                // with s_and_b32 vcc_hi, vcc_lo, 0xff and counts it with v_mbcnt_lo_u32_b32 vcc_hi.
                const bool counts_word =
                    track_words && b.is_compute && in.fmt == Rdna2Format::VOP3 &&
                    (in.opcode == 0x365 || in.opcode == 0x366) &&
                    (in.src[0].kind == OperandKind::SGPR ||
                     (in.src[0].kind == OperandKind::Special && in.src[0].value == 107)) &&
                    is_data(in.src[0].value) && guest->defined(in, in.src[0].value);
                if (counts_word)
                    words.mbcnt_words.insert(in.pc);
                else
                    words.mbcnt_words.erase(in.pc);

                // The dispatcher may use a false backing value for a physical VCC lifetime that is
                // provably dead. Do not let that implementation placeholder become observable: every
                // instruction whose ISA encoding requires a VCC mask must see one on all incoming
                // paths. Explicit SGPR operands remain governed by the data/mask-domain checks below.
                const int implicit_vcc = implicit_vcc_mask_source(in);
                // A vector instruction takes a number in VCC as one bit per lane (wave32_word_lane_bit).
                const bool lane_bits_of_word =
                    implicit_vcc >= 0 && track_words && b.is_compute &&
                    (in.fmt == Rdna2Format::VOP2 ||
                     (in.fmt == Rdna2Format::VOP3 && in.opcode < 0x130)) &&
                    is_data(implicit_vcc) && guest->defined(in, implicit_vcc);
                if (implicit_vcc >= 0 && !counts_word && !lane_bits_of_word &&
                    (!masks.contains(implicit_vcc) || ambiguous.contains(implicit_vcc))) {
                    return dispatcher::reject_cfg(b, in.pc, "missing-wave32-vcc-mask");
                }

                bool reads_ambiguous = false;
                // An image operation without a sampler leaves that operand's field at s0.
                const bool no_sampler =
                    in.fmt == Rdna2Format::MIMG && !rdna2_mimg_reads_sampler(in);
                for (uint32_t source = 0; source < in.n_src; ++source) {
                    if (source == 2 && no_sampler) continue;
                    if ((in.src[source].kind == OperandKind::SGPR ||
                         in.src[source].kind == OperandKind::Special)) {
                        const int reg = in.src[source].value;
                        reads_ambiguous |= ambiguous.contains(reg);
                        for (int base : b64_ambiguous)
                            reads_ambiguous |= reg == base || reg == base + 1;
                    }
                }
                if (in.fmt == Rdna2Format::SOPP && (in.opcode == 0x06 || in.opcode == 0x07) &&
                    ambiguous.contains(106))
                    reads_ambiguous = true;
                if (reads_ambiguous) {
                    return dispatcher::reject_cfg(b, in.pc, "wave32-ambiguous-mask-read");
                }

                bool writes_b32_mask = false;
                auto register_mask = [&](const Operand& source) {
                    // EXEC_HI is the architectural zero dword in Wave32, not the second half of
                    // a live mask. Keep this transfer classification aligned with emit_alu's
                    // scalar materialization so an ordinary value derived from EXEC_HI survives
                    // dispatcher save/reload boundaries as scalar data.
                    return (source.kind == OperandKind::Special && source.value == 126) ||
                           ((source.kind == OperandKind::SGPR ||
                             source.kind == OperandKind::Special) &&
                            (masks.contains(source.value) || b64_masks.contains(source.value)));
                };
                auto source_mask = [&](const Operand& source) {
                    return register_mask(source) || source.kind == OperandKind::InlineInt ||
                           source.kind == OperandKind::Literal;
                };
                if (in.fmt == Rdna2Format::SOP1 &&
                    (in.opcode == 0x03 || in.opcode == 0x07 || in.opcode == 0x09 ||
                     sop1_opcode_is_emitted_saveexec_b32(in.opcode))) {
                    const bool source_is_mask =
                        register_mask(in.src[0]) ||
                        (in.dst.value == 126 && in.src[0].kind == OperandKind::InlineInt);
                    writes_b32_mask =
                        source_is_mask && in.dst.value != 127 &&
                        (!sop1_opcode_is_emitted_saveexec_b32(in.opcode) || in.dst.value != 126);
                }
                if (in.fmt == Rdna2Format::SOP2 &&
                    (in.opcode == 0x0a ||
                     (in.opcode >= 0x0e && in.opcode <= 0x1c && (in.opcode & 1u) == 0))) {
                    const bool scalar_vcc_bridge =
                        compute_scalar_vcc_bridge && is_scalar_cselect_b32_to_vcc_lo(in);
                    const bool scalar_vcchi_packet = compute_scalar_vcc_bridge &&
                                                     b.native_subgroup_size == 32 &&
                                                     is_gtav_wave32_vcchi_scalar_packet(in);
                    const bool mask_domain = in.dst.value == 126 || in.src[0].value == 126 ||
                                             in.src[1].value == 126 ||
                                             (((in.src[0].kind == OperandKind::SGPR ||
                                                in.src[0].kind == OperandKind::Special) &&
                                               masks.contains(in.src[0].value))) ||
                                             (((in.src[1].kind == OperandKind::SGPR ||
                                                in.src[1].kind == OperandKind::Special) &&
                                               masks.contains(in.src[1].value)));
                    writes_b32_mask =
                        !scalar_vcchi_packet &&
                        (scalar_vcc_bridge || (mask_domain && source_mask(in.src[0]) &&
                                               source_mask(in.src[1]) && in.dst.value != 127));
                }

                int b32_write_reg = writes_b32_mask ? in.dst.value : -1;
                const bool wave32_b64_vcc_mask_write =
                    in.fmt == Rdna2Format::SOP2 && in.dst.value == 106 && in.opcode >= 0x0f &&
                    in.opcode <= 0x1d && (in.opcode & 1u) == 1 && source_mask(in.src[0]) &&
                    source_mask(in.src[1]);
                if (wave32_b64_vcc_mask_write) b32_write_reg = 106;
                // The old EXEC goes to the destination whatever the source is: a plain number too.
                if (in.fmt == Rdna2Format::SOP1 && in.dst.value <= 106 &&
                    sop1_opcode_is_emitted_saveexec_b32(in.opcode))
                    b32_write_reg = in.dst.value;
                if (track_words && spills.reloads_mask(in)) b32_write_reg = in.dst.value;
                if (in.fmt == Rdna2Format::VOP3 && in.opcode >= 0x128 && in.opcode <= 0x12a &&
                    in.sdst.kind == OperandKind::SGPR) {
                    const Operand& carry_in = in.src[2];
                    if (register_mask(carry_in)) b32_write_reg = in.sdst.value;
                } else if (vop3b_fresh_carry_output(in)) {
                    b32_write_reg = in.sdst.value;
                }

                // B64 mask-shaped instructions are not sufficient to prove a live mask lifetime:
                // s_mov_b64 and the logical family also move ordinary 64-bit scalar data. Require
                // their sources to be masks in the current path state. Saveexec always writes OLD
                // EXEC to its explicit destination, while BFM and VOP3B construct fresh masks.
                bool writes_b64_mask = false;
                if (in.fmt == Rdna2Format::SOP1 && in.dst.value <= 105) {
                    if (in.opcode == 0x04 || in.opcode == 0x08 || in.opcode == 0x0a)
                        // A literal is two numbers, as emit_alu moves it, and no pair of masks.
                        writes_b64_mask =
                            source_mask(in.src[0]) &&
                            (in.opcode != 0x04 || in.src[0].kind != OperandKind::Literal);
                    else if ((in.opcode >= 0x24 && in.opcode <= 0x2b) || in.opcode == 0x37 ||
                             in.opcode == 0x38)
                        writes_b64_mask = true;
                }
                if (in.fmt == Rdna2Format::SOP2 && in.dst.value <= 105) {
                    if (in.opcode == 0x25)
                        writes_b64_mask = !s_bfm_b64_is_a_number(in, b.wave_size);
                    else if (in.opcode == 0x0b ||
                             (in.opcode >= 0x0f && in.opcode <= 0x1d && (in.opcode & 1u) == 1))
                        writes_b64_mask = source_mask(in.src[0]) && source_mask(in.src[1]);
                }
                const bool vop3_b32_carry =
                    in.fmt == Rdna2Format::VOP3 &&
                    ((in.opcode >= 0x128 && in.opcode <= 0x12a) || vop3b_fresh_carry_output(in));
                // rdna2_decode populates `sdst` only for its explicit ten-opcode VOP3B whitelist:
                // add/sub carry, div-scale flag, and 64-bit multiply-add carry outputs. Each SDST
                // is a per-lane scalar mask/flag; ordinary VOP3A scalar data never appears here
                // (v_readlane uses `dst`, not `sdst`).
                if (vop3_writes_mask_sdst(in) && !vop3_b32_carry && in.sdst.value <= 105)
                    writes_b64_mask = true;
                int b64_write_reg =
                    writes_b64_mask ? (in.fmt == Rdna2Format::VOP3 ? in.sdst.value : in.dst.value)
                                    : -1;

                auto erase_b64_overlapping = [&](int base, uint32_t width) {
                    auto erase = [&](std::set<int>& values) {
                        for (auto it = values.begin(); it != values.end();) {
                            const int mask_base = *it;
                            if (base < mask_base + 2 && mask_base < base + static_cast<int>(width))
                                it = values.erase(it);
                            else
                                ++it;
                        }
                    };
                    erase(b64_masks);
                    erase(b64_ambiguous);
                };

                for_each_scalar_write(
                    in,
                    [&](int base, uint32_t width) {
                        const bool one_word_write = base == b32_write_reg;
                        const uint32_t effective_width = one_word_write ? 1u : width;
                        erase_b64_overlapping(base, effective_width);
                        for (uint32_t word = 0; word < effective_width; ++word) {
                            const int reg = base + static_cast<int>(word);
                            if (!one_word_write || reg != b32_write_reg) {
                                masks.erase(reg);
                                ambiguous.erase(reg);
                            }
                        }
                        if (one_word_write && b32_write_reg != 126) {
                            masks.insert(b32_write_reg);
                            ambiguous.erase(b32_write_reg);
                        }
                    },
                    proven_wave32_masks);

                if (b64_write_reg >= 0) {
                    for (int word = 0; word < 2; ++word) {
                        masks.erase(b64_write_reg + word);
                        ambiguous.erase(b64_write_reg + word);
                    }
                    b64_masks.insert(b64_write_reg);
                    b64_ambiguous.erase(b64_write_reg);
                }

                // Every non-CMPX VOPC destination is a one-word mask in proven Wave32, including
                // explicit ordinary SGPRs. CMPX writes EXEC only and establishes no VCC lifetime.
                if (in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode)) {
                    const int destination = in.dst.kind == OperandKind::SGPR ? in.dst.value : 106;
                    erase_b64_overlapping(destination, 1);
                    masks.insert(destination);
                    ambiguous.erase(destination);
                }
                if (track_words) {
                    std::vector<std::pair<int, uint32_t>> scalar_writes;
                    for_each_scalar_write(
                        in,
                        [&](int base, uint32_t width) { scalar_writes.emplace_back(base, width); },
                        proven_wave32_masks);
                    std::vector<int> vector_writes;
                    for_each_possible_vector_write(in, max_vgpr,
                                                   [&](int reg) { vector_writes.push_back(reg); });
                    const auto is_mask = [&](int reg) {
                        return reg == 126 || (masks.contains(reg) && !ambiguous.contains(reg));
                    };
                    if (spills.advance(in, is_data, is_mask, scalar_writes, vector_writes))
                        words.data_writelanes.insert(in.pc);
                    else
                        words.data_writelanes.erase(in.pc);
                    for (const auto& [base, width] : scalar_writes)
                        for (uint32_t word = 0; word < width; ++word)
                            scalar_words.insert(base + static_cast<int>(word));
                    if (writes_vcc_as_mask(in)) vcc_number = false;
                    if (std::ranges::any_of(scalar_writes, [](const auto& write) {
                            return write.first <= 106 &&
                                   write.first + static_cast<int>(write.second) > 106;
                        }))
                        vcc_number = is_data(106);
                    if (scalar_instruction_writes_scc(in)) {
                        // The numeric inputs must be genuine AND the current lowering must publish
                        // scalar SCC, not the backing false used for an unavailable mask reduction.
                        const bool mask_result =
                            writes_b32_mask || writes_b64_mask || wave32_b64_vcc_mask_write ||
                            ((in.fmt == Rdna2Format::SOP1 || in.fmt == Rdna2Format::SOP2) &&
                             (in.dst.value == 126 || in.dst.value == 127));
                        const bool fragment_vote =
                            b.is_fragment && initial.reads_scc &&
                            ((in.fmt == Rdna2Format::SOP1 &&
                              (sop1_opcode_is_emitted_saveexec_b32(in.opcode) ||
                               in.opcode == kSop1OpcodeAndSaveexecB64)) ||
                             (in.fmt == Rdna2Format::SOP2 && in.opcode >= 0x0e &&
                              in.opcode <= 0x1d));
                        // CONFIDENCE: HIGH -- the dispatcher emits SCC=ANY(result) at these exact
                        // last B32 logicals before a scalar branch. Admit only a current one-word
                        // mask with genuine sources and a complete producing Wave32 launch. An
                        // inverted mask may have set bits outside a partial launch's host cohort.
                        // The existing MAY marks and CFG MUST meet still reject tainted/one-arm data.
                        const bool compute_vote = complete_native_vote_launch && writes_b32_mask &&
                                                  native_mask_scc_vote_pcs.contains(in.pc);
                        scalar_scc = !mask_result || fragment_vote || compute_vote;
                    }
                }
            }

            for (uint32_t successor : successors[block]) {
                const bool zero_vcc = track_words && keeps_zero_vcc_word(b) && last &&
                                      edge_has_zero_vcc(*last, starts[successor]);
                const bool edge_vcc_number = vcc_number || zero_vcc;
                auto edge_words = scalar_words;
                if (zero_vcc) edge_words.insert(106);
                if (!b32_mask_reachable[successor]) {
                    words.scalar_words[successor] = edge_words;
                    vcc_number_in[successor] = edge_vcc_number;
                    words.scalar_scc[successor] = scalar_scc;
                    words.data_slots[successor] = spills.data_slots;
                    words.mask_slots[successor] = spills.mask_slots;
                    words.untyped_reloads[successor] = spills.untyped_reloads;
                    b32_mask_reachable[successor] = true;
                    b32_mask_in[successor] = masks;
                    b32_mask_ambiguous_in[successor] = ambiguous;
                    b64_mask_in[successor] = b64_masks;
                    b64_mask_ambiguous_in[successor] = b64_ambiguous;
                    pending.push_back(successor);
                } else {
                    std::set<int> joined_masks;
                    std::set<int> joined_ambiguous = b32_mask_ambiguous_in[successor];
                    std::set_intersection(b32_mask_in[successor].begin(),
                                          b32_mask_in[successor].end(), masks.begin(), masks.end(),
                                          std::inserter(joined_masks, joined_masks.end()));
                    // An empty VCC is the number zero as well: next to a number it is one.
                    const auto number_on_both = [&](int reg) {
                        return reg == 106 && edge_vcc_number && vcc_number_in[successor];
                    };
                    for (int reg : b32_mask_in[successor])
                        if (!masks.contains(reg) && !number_on_both(reg))
                            joined_ambiguous.insert(reg);
                    for (int reg : masks)
                        if (!b32_mask_in[successor].contains(reg) && !number_on_both(reg))
                            joined_ambiguous.insert(reg);
                    joined_ambiguous.insert(ambiguous.begin(), ambiguous.end());
                    for (int reg : joined_ambiguous) joined_masks.erase(reg);
                    std::set<int> joined_b64_masks;
                    std::set<int> joined_b64_ambiguous = b64_mask_ambiguous_in[successor];
                    std::set_intersection(b64_mask_in[successor].begin(),
                                          b64_mask_in[successor].end(), b64_masks.begin(),
                                          b64_masks.end(),
                                          std::inserter(joined_b64_masks, joined_b64_masks.end()));
                    for (int reg : b64_mask_in[successor])
                        if (!b64_masks.contains(reg)) joined_b64_ambiguous.insert(reg);
                    for (int reg : b64_masks)
                        if (!b64_mask_in[successor].contains(reg)) joined_b64_ambiguous.insert(reg);
                    joined_b64_ambiguous.insert(b64_ambiguous.begin(), b64_ambiguous.end());
                    for (int reg : joined_b64_ambiguous) joined_b64_masks.erase(reg);
                    auto joined_words = words.scalar_words[successor];
                    std::erase_if(joined_words, [&](int reg) { return !edge_words.contains(reg); });
                    const bool joined_vcc_number = vcc_number_in[successor] && edge_vcc_number;
                    const bool joined_scc = words.scalar_scc[successor] && scalar_scc;
                    const SpillWords before{words.data_slots[successor],
                                            words.mask_slots[successor],
                                            words.untyped_reloads[successor]};
                    SpillWords joined_spills = before;
                    joined_spills.meet(spills);
                    if (joined_words != words.scalar_words[successor] ||
                        joined_vcc_number != vcc_number_in[successor] ||
                        joined_scc != words.scalar_scc[successor] || joined_spills != before ||
                        joined_masks != b32_mask_in[successor] ||
                        joined_ambiguous != b32_mask_ambiguous_in[successor] ||
                        joined_b64_masks != b64_mask_in[successor] ||
                        joined_b64_ambiguous != b64_mask_ambiguous_in[successor]) {
                        words.scalar_words[successor] = std::move(joined_words);
                        vcc_number_in[successor] = joined_vcc_number;
                        words.scalar_scc[successor] = joined_scc;
                        words.data_slots[successor] = std::move(joined_spills.data_slots);
                        words.mask_slots[successor] = std::move(joined_spills.mask_slots);
                        words.untyped_reloads[successor] = std::move(joined_spills.untyped_reloads);
                        b32_mask_in[successor] = std::move(joined_masks);
                        b32_mask_ambiguous_in[successor] = std::move(joined_ambiguous);
                        b64_mask_in[successor] = std::move(joined_b64_masks);
                        b64_mask_ambiguous_in[successor] = std::move(joined_b64_ambiguous);
                        pending.push_back(successor);
                    }
                }
            }
        }
        for (const auto& masks : b32_mask_in)
            for (int reg : masks)
                if (reg <= 107) static_mask_keys.insert(reg);
        for (const auto& masks : b64_mask_in)
            for (int reg : masks)
                if (reg <= 105) static_mask_keys.insert(reg);
    }

    return true;
}
}   // namespace prosper::gpu
