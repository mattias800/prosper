// dispatch_groups.cpp -- which blocks share one switch case, and what each case reads and writes.
#include "gpu/recompiler/instructions_in.hpp"
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/dispatcher/service_recognizers.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_dpp_quad_or.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu::dispatcher {
namespace {

void solve_scalar_may_writes(const RegState& initial, const DispatchBlocks& blocks,
                             DispatchGroups& groups) {
    groups.scalar_may_write_in.resize(blocks.starts.size());
    groups.scalar_reachable.resize(blocks.starts.size(), false);
    if (!groups.scalar_may_write_in.empty()) {
        groups.scalar_may_write_in.front() = initial.sreg_written;
        groups.scalar_reachable.front() = true;
    }
    bool provenance_changed = true;
    while (provenance_changed) {
        provenance_changed = false;
        for (uint32_t block = 0; block < blocks.starts.size(); ++block) {
            if (!groups.scalar_reachable[block]) continue;
            std::unordered_set<int> out = groups.scalar_may_write_in[block];
            out.insert(blocks.scalar_writes[block].begin(), blocks.scalar_writes[block].end());
            for (uint32_t successor : blocks.successors[block]) {
                if (!groups.scalar_reachable[successor]) {
                    groups.scalar_reachable[successor] = true;
                    provenance_changed = true;
                }
                const size_t before = groups.scalar_may_write_in[successor].size();
                groups.scalar_may_write_in[successor].insert(out.begin(), out.end());
                provenance_changed |= groups.scalar_may_write_in[successor].size() != before;
            }
        }
    }
}

// A block that ends at a wave operation, which must execute as one uniform switch case.
bool is_synchronized(const Rdna2Inst& in, const ServicePlan& services,
                     const ServiceRecognizers& recognize, const ComputeDppQuadOrService& quad_or,
                     const PacketRawMasks& packet_raw_masks) {
    return services.mbcnt_event_for_pc.contains(in.pc) ||
           services.append_event_for_pc.contains(in.pc) || services.swizzle_pcs.contains(in.pc) ||
           services.bpermute_event_for_pc.contains(in.pc) ||
           services.fragment_dpp_min_row_shr_pcs.contains(in.pc) ||
           services.compute_dpp_row_shr_pcs.contains(in.pc) ||
           services.compute_dpp_row_ror8_pcs.contains(in.pc) || quad_or.contains(in.pc) ||
           services.compute_dpp_add_row_mask_pcs.contains(in.pc) ||
           services.packet_wqm_event_for_pc.contains(in.pc) || packet_raw_masks.contains(in.pc) ||
           services.lds_fminmax_pcs.contains(in.pc) ||
           recognize.mask_zero_compare_candidate_source(in) >= 0 ||
           recognize.exec_saved_mask_compare_source(in) >= 0 ||
           recognize.saved_mask_pair_compare_sources(in)[0] >= 0 ||
           recognize.vopc_mask_zero_compare_source(in) >= 0 ||
           recognize.vopc_compares_two_masks(in) || services.b64_mask_scc_vote_pcs.contains(in.pc);
}

void accumulate_effects(const DispatchBlocks& blocks, DispatchGroups& groups) {
    groups.vector_reads.resize(groups.blocks.size());
    groups.vector_writes.resize(groups.blocks.size());
    groups.scalar_writes.resize(groups.blocks.size());
    for (uint32_t dispatch = 0; dispatch < groups.blocks.size(); ++dispatch) {
        for (uint32_t block : groups.blocks[dispatch]) {
            groups.vector_reads[dispatch].insert(blocks.vector_reads[block].begin(),
                                                 blocks.vector_reads[block].end());
            groups.vector_writes[dispatch].insert(blocks.vector_writes[block].begin(),
                                                  blocks.vector_writes[block].end());
            groups.scalar_writes[dispatch].insert(blocks.scalar_writes[block].begin(),
                                                  blocks.scalar_writes[block].end());
        }
    }
}

}   // namespace

SavedMaskPairEvents plan_saved_mask_pair_events(const SpirvCompute& b,
                                                const std::vector<Rdna2Inst>& ins,
                                                const ServiceRecognizers& recognize,
                                                const PcValidity& proofs) {
    SavedMaskPairEvents result;
    if (b.is_fragment) {
        for (const auto& in : ins) {
            if (in.is_end) break;
            if (!proofs.saved_mask_pair_compare.contains(in.pc)) continue;
            const auto sources = recognize.saved_mask_pair_compare_sources(in);
            if (sources[0] < 0) continue;
            result.events.push_back({sources[0], sources[1], in.opcode});
            result.event_for_pc.emplace(in.pc, static_cast<uint32_t>(result.events.size()));
        }
    }
    return result;
}

// The native exact-wave path does not need to return to a synchronized common phase after a
// plain unconditional edge.  Fuse maximal forward chains whose successor has no other
// predecessor; the successor cannot be entered from outside the chain, so keeping its register
// state in SSA is equivalent to a dispatcher save/reload without duplicating guest code.  Keep
// backward edges as dispatcher iterations (they form loops), and end a chain at every wave op
// that must execute as one uniform switch case.
DispatchGroups plan_groups(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                           const RegState& initial, const ServiceRecognizers& recognize,
                           const ComputeDppQuadOrService& quad_or,
                           const PacketRawMasks& packet_raw_masks, const DispatchPlan& plan) {
    const auto& shape = plan.shape;
    const auto& services = plan.services;
    const auto& blocks = plan.blocks;
    DispatchGroups groups;
    solve_scalar_may_writes(initial, blocks, groups);
    groups.dispatch_for_block.resize(blocks.starts.size(), UINT32_MAX);
    std::vector<uint32_t> predecessor_count(blocks.starts.size(), 0);
    for (const auto& edges : blocks.successors)
        for (uint32_t successor : edges)
            if (successor < predecessor_count.size()) ++predecessor_count[successor];
    std::vector<bool> synchronized_block(blocks.starts.size(), false);
    std::vector<bool> conditional_block(blocks.starts.size(), false);
    for (uint32_t block = 0; block < blocks.starts.size(); ++block) {
        const uint32_t lo = blocks.starts[block];
        const uint32_t hi =
            block + 1 < blocks.starts.size() ? blocks.starts[block + 1] : UINT32_MAX;
        for (const auto& in : instructions_in(ins, lo, hi)) {
            synchronized_block[block] =
                synchronized_block[block] ||
                is_synchronized(in, services, recognize, quad_or, packet_raw_masks);
            conditional_block[block] =
                conditional_block[block] ||
                (!recognize.linearized_branch(in) && in.fmt == Rdna2Format::SOPP &&
                 in.opcode >= 0x04 && in.opcode <= 0x09 && in.opcode != 0x03);
        }
    }
    for (uint32_t first = 0; first < blocks.starts.size(); ++first) {
        // MUST facts exist only for entry-reachable blocks (both arms of every conditional). A
        // fragment block behind an S_BRANCH, or in an unselected jump-table target's routine
        // (#5558), has no live operand to judge: it is left out, and an edge into it refuses.
        if ((b.is_fragment || b.is_fragment_packet()) && !groups.scalar_reachable[first]) continue;
        if (groups.dispatch_for_block[first] != UINT32_MAX) continue;
        const uint32_t dispatch = static_cast<uint32_t>(groups.blocks.size());
        groups.blocks.push_back({});
        uint32_t block = first;
        while (true) {
            groups.dispatch_for_block[block] = dispatch;
            groups.blocks.back().push_back(block);
            if (!shape.direct_dispatch || synchronized_block[block] || conditional_block[block] ||
                blocks.successors[block].size() != 1)
                break;
            const uint32_t successor = blocks.successors[block].front();
            if (successor <= block || predecessor_count[successor] != 1 ||
                groups.dispatch_for_block[successor] != UINT32_MAX)
                break;
            block = successor;
        }
    }
    accumulate_effects(blocks, groups);
    return groups;
}

}   // namespace prosper::gpu::dispatcher
