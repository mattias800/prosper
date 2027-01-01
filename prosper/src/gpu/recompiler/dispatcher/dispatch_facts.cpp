// dispatch_facts.cpp -- fills the tags and the validity of one region's plan. The validity analysis
// answers first; the two tag solvers ask it whether a word is genuine.
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/dispatcher/guest_validity.hpp"
#include "gpu/recompiler/dispatcher/service_recognizers.hpp"
#include "gpu/recompiler/dispatcher/wave64_mask_facts.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_mask_half_alias.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_wave32_dispatch_words.hpp"

#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace prosper::gpu::dispatcher {
namespace {

void publish_wave32(Wave32DispatchWords words, DispatchPlan& plan) {
    auto& validity = plan.validity;
    validity.at_pc.scc_branch = std::move(words.scalar_scc_branches);
    validity.at_pc.scalar_data_writelane = std::move(words.data_writelanes);
    validity.at_pc.mbcnt_word = std::move(words.mbcnt_words);
    for (uint32_t block = 0; block < words.reachable.size(); ++block) {
        if (!words.reachable[block]) continue;
        plan.tags.in[block] = BlockTags{.mask_pairs = std::move(words.pairs[block]),
                                        .mask_words = std::move(words.masks[block]),
                                        .ambiguous_pairs = std::move(words.ambiguous_pairs[block]),
                                        .ambiguous_words = std::move(words.ambiguous[block]),
                                        .scalar_words = std::move(words.scalar_words[block]),
                                        .scalar_scc = words.scalar_scc[block]};
        if (auto& tags = plan.tags.in[block]) {
            for (const auto& slot : words.data_slots[block])
                tags->slot_domains.emplace(slot, SpillSlotDomain::Data);
            for (const auto& slot : words.mask_slots[block])
                tags->slot_domains.emplace(slot, SpillSlotDomain::MaskLo);
        }
    }
}

void publish_wave64(Wave64Solution solution, DispatchPlan& plan) {
    for (uint32_t block = 0; block < solution.in.size(); ++block)
        if (solution.reachable[block]) plan.tags.in[block] = std::move(solution.in[block].tags);
}

// Where the values are: the tags, and the proofs per instruction that go with them.
bool solve_tags(const SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                const ServiceRecognizers& recognize, const ComputeDppQuadOrService& quad_or,
                const PacketRawMasks& packet_raw_masks, const GuestWordValidity* guest,
                DispatchPlan& plan) {
    const auto& ins = request.ins;
    const auto& shape = plan.shape;
    const auto& blocks = plan.blocks;
    auto& registers = plan.registers;
    auto& tags = plan.tags;
    const size_t count = blocks.starts.size();
    tags.in.resize(count);
    Wave32DispatchWords wave32_words(count);
    if (!analyze_wave32_dispatch_words(
            b, ins, initial, blocks.starts, blocks.successors, registers.direct_descriptor_sregs,
            wave32_words, registers.static_mask_keys, plan.validity.at_pc.saved_mask_pair_compare,
            [&](const Rdna2Inst& in) { return recognize.saved_mask_pair_compare_sources(in); },
            plan.services.native_b32_mask_scc_vote_pcs, guest))
        return false;
    publish_wave32(std::move(wave32_words), plan);

    // Which Wave64 mask half each spill slot and reloaded SGPR holds (rdna2_mask_half_alias.hpp).
    tags.mask_half_sregs.resize(count);
    tags.mask_half_reachable.resize(count, false);
    analyze_wave64_mask_half_aliases(
        b, ins, blocks.starts, blocks.successors,
        [&](const Rdna2Inst& in, const std::function<void(int)>& visit) {
            for_each_possible_vector_write(in, registers.max_observable_vgpr, visit);
        },
        tags.mask_half_sregs, tags.mask_half_reachable,
        {tags.readlane_half_for_pc, tags.writelane_alias_pcs},
        shape.barrier_half_phase ? request.barrier_halves : nullptr, &tags.terminal_mask_half_slots,
        shape.end_pc);
    Wave64Solution wave64;
    if (!solve_wave64_mask_facts(b, request, initial, recognize, quad_or, packet_raw_masks, plan,
                                 guest, wave64))
        return false;
    publish_wave64(std::move(wave64), plan);
    return true;
}

void publish_emitter_proofs(const std::vector<Rdna2Inst>& ins, const DispatchPlan& plan,
                            SpirvCompute& b) {
    // A pc that an earlier attempt on this builder proved loses the proof if this one does not
    // repeat it.
    auto* const observed =
        b.placeholder_origin_program ? b.placeholder_origin_program->observations.get() : nullptr;
    if (observed) observed->note_change(PlaceholderOriginObservations::kAnyInstruction);
    for (const auto& in : ins) {
        if (observed) {
            observed->arbitrary_first_lanes.erase(in.pc);
            observed->arbitrary_scalar_reads.erase(in.pc);
        }
        b.vcc_b32_scalar_result_pcs.erase(in.pc);
        b.vcc_b32_scalar_pair_pcs.erase(in.pc);
        b.vcc_bfe_u64_scalar_result_pcs.erase(in.pc);
        b.relative_indices.erase(in.pc);
    }
    const auto add = [](auto& to, const auto& from) { to.insert(from.begin(), from.end()); };
    const auto& proofs = plan.validity.at_pc;
    const auto& tags = plan.tags;
    if (observed) {
        add(observed->arbitrary_first_lanes, proofs.first_lane_arbitrary);
        add(observed->arbitrary_scalar_reads, proofs.arbitrary_scalar_read);
    }
    add(b.vcc_b32_scalar_result_pcs, proofs.vcc_b32_result);
    add(b.relative_indices, proofs.relative_indices);
    add(b.vcc_b32_scalar_pair_pcs, proofs.vcc_b32_pair);
    add(b.vcc_pack_scalar_pair_pcs, proofs.vcc_pack_pair);
    add(b.vcc_bfe_u64_scalar_result_pcs, proofs.vcc_bfe_u64_result);
    add(b.wave64_mask_writelane_alias_pcs, tags.writelane_alias_pcs);
    add(b.wave64_mask_high_half_writelane_pcs, tags.high_half_writelane_pcs);
    for (const auto& [pc, half] : tags.readlane_half_for_pc)
        b.wave64_mask_readlane_half_for_pc[pc] = half;
}

}   // namespace

bool plan_facts(SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                const ServiceRecognizers& recognize, const ComputeDppQuadOrService& quad_or,
                const PacketRawMasks& packet_raw_masks, DispatchPlan& plan) {
    auto& validity = plan.validity;
    validity.in.resize(plan.blocks.starts.size());
    validity.tracked = b.is_compute || b.is_fragment;
    std::optional<GuestValidity> guest;
    if (validity.tracked) guest.emplace(b, request, initial, plan);
    const bool solved = solve_tags(b, request, initial, recognize, quad_or, packet_raw_masks,
                                   guest ? &*guest : nullptr, plan);
    if (solved && guest) guest->publish(plan);
    // Also after a refusal: the structured emitter may still take the region on this builder, and it
    // reads the mask-half entries.
    publish_emitter_proofs(request.ins, plan, b);
    return solved;
}

}   // namespace prosper::gpu::dispatcher
