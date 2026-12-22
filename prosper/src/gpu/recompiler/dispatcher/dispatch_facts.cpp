// dispatch_facts.cpp -- runs the mask-domain analyses of one region, in dependency order.
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/dispatcher/service_recognizers.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_mask_half_alias.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu::dispatcher {

bool plan_facts(SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                const ServiceRecognizers& recognize, const ComputeDppQuadOrService& quad_or,
                const PacketRawMasks& packet_raw_masks, DispatchPlan& plan) {
    const auto& ins = request.ins;
    const auto& shape = plan.shape;
    const auto& services = plan.services;
    const auto& blocks = plan.blocks;
    auto& registers = plan.registers;
    auto& facts = plan.facts;
    facts.wave32_words = Wave32DispatchWords(blocks.starts.size());
    if (!analyze_wave32_dispatch_words(
            b, ins, initial, blocks.starts, blocks.successors, registers.direct_descriptor_sregs,
            facts.wave32_words, registers.static_mask_keys, facts.saved_mask_pair_compare_pcs,
            [&](const Rdna2Inst& in) { return recognize.saved_mask_pair_compare_sources(in); },
            services.native_b32_mask_scc_vote_pcs, shape.barrier_half_phase))
        return false;

    // Which Wave64 mask half each spill slot and reloaded SGPR holds (rdna2_mask_half_alias.hpp).
    facts.wave64_mask_half_sreg_in.resize(blocks.starts.size());
    facts.wave64_mask_half_reachable.resize(blocks.starts.size(), false);
    analyze_wave64_mask_half_aliases(
        b, ins, blocks.starts, blocks.successors,
        [&](const Rdna2Inst& in, const std::function<void(int)>& visit) {
            for_each_possible_vector_write(in, registers.max_observable_vgpr, visit);
        },
        facts.wave64_mask_half_sreg_in, facts.wave64_mask_half_reachable,
        shape.barrier_half_phase ? request.barrier_halves : nullptr,
        &facts.terminal_mask_half_slots, shape.end_pc);
    return solve_wave64_mask_facts(b, request, initial, recognize, quad_or, packet_raw_masks, plan);
}

}   // namespace prosper::gpu::dispatcher
