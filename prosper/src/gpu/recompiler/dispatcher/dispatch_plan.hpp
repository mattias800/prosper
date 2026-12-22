// dispatch_plan.hpp -- everything the CFG dispatcher decides before it emits its loop.
// The plan is plain data. Emission reads it and never writes it.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace prosper::gpu {
class ComputeDppQuadOrService;
class NativeBarrierHalfProof;
struct FragmentPacketMaskRequirements;
struct PacketRawMasks;
struct PacketVgprDefinedness;
struct RegState;
struct ShaderResourceTable;
struct SpirvCompute;
}   // namespace prosper::gpu

namespace prosper::gpu::dispatcher {

struct ServiceRecognizers;

// The arguments of one dispatcher region, as emit_cfg_state_machine received them.
struct DispatchRequest {
    const std::vector<Rdna2Inst>& ins;
    const std::unordered_set<uint32_t>& safe;
    const ShaderResourceTable* rt;
    bool allow_exec_update;
    bool allow_smem;
    const std::function<bool(RegState&, const Rdna2Inst&)>& exp_fn;
    const uint32_t* code;
    size_t dwords;
    uint32_t initial_active;
    bool synchronize_lds_fminmax;
    const std::function<int(RegState&, const Rdna2Inst&)>& packet_instruction;
    PacketVgprDefinedness* packet_definedness;
    const FragmentPacketMaskRequirements* packet_masks;
    NativeBarrierHalfProof* barrier_halves;
};

// What kind of dispatcher this region needs.
struct DispatchShape {
    bool graphics = false;
    bool barrier_half_phase = false;
    bool proven_wave32_masks = false;
    bool compute_scalar_vcc_bridge = false;
    bool has_synchronized_lds_store = false;
    bool has_synchronized_lds_fminmax = false;
    bool direct_dispatch = false;   // no synchronized common phases after the switch
    uint32_t end_pc = UINT32_MAX;
    uint32_t wave_count = 0;
    uint32_t padded_lanes = 0;
};

// pc -> 1-based event of one service, plus the registers its common phase may write.
using EventForPc = std::unordered_map<uint32_t, uint32_t>;

struct ServicePlan {
    std::set<uint32_t> start_set;   // guest PCs that begin a block
    // The services this dispatcher synchronizes: the service predicate that SplitPolicy carries
    // into build_guest_cfg (IR_CONTROL_FLOW_PLAN step 5).
    std::unordered_set<uint32_t> service_pcs;
    std::unordered_set<uint32_t> native_b32_mask_scc_vote_pcs, b64_mask_scc_vote_pcs;
    EventForPc mbcnt_event_for_pc, append_event_for_pc;   // 0-based, unlike the others
    bool has_gds_append = false, has_lds_append = false;
    std::unordered_set<uint32_t> swizzle_pcs;
    EventForPc bpermute_event_for_pc;
    std::unordered_set<uint32_t> fragment_dpp_min_row_shr_pcs;
    EventForPc fragment_dpp_min_event_for_pc;
    std::set<int> fragment_dpp_min_row_shr_dsts;
    std::unordered_set<uint32_t> compute_dpp_row_shr_pcs;
    EventForPc compute_dpp_row_shr_event_for_pc;
    std::set<int> compute_dpp_row_shr_dsts;
    bool has_compute_dpp_row_maximum = false, has_compute_dpp_row_or = false;
    std::unordered_set<uint32_t> compute_dpp_row_ror8_pcs;
    EventForPc compute_dpp_ror8_event_for_pc;
    std::set<int> compute_dpp_row_ror8_dsts;
    bool has_compute_dpp_row_fadd = false;
    std::unordered_set<uint32_t> compute_dpp_add_row_mask_pcs;
    EventForPc portable_mask_ffbh_event_for_pc;
    std::set<int> portable_mask_ffbh_dsts;
    EventForPc portable_mask_reduction_event_for_pc;
    std::set<int> portable_mask_reduction_dsts;
    EventForPc packet_wqm_event_for_pc;
    std::set<int> packet_wqm_dsts;
    EventForPc portable_readlane_event_for_pc;
    std::set<int> portable_readlane_dsts;
    EventForPc portable_readfirstlane_event_for_pc;
    std::set<int> portable_readfirstlane_dsts;
    std::unordered_set<uint32_t> synchronized_lds_store_pcs, lds_fminmax_pcs;
    bool has_portable_compute_dpp_row_shr = false, has_portable_compute_dpp_ror8 = false;
    bool has_portable_compute_dpp = false, has_portable_compute_bpermute = false;
};

// Word offsets in the Workgroup scratch array.
struct ScratchLayout {
    uint32_t dpp_value_base = 0;
    uint32_t dpp_metadata_base = 0;
    uint32_t wave_result_base = 0;
    uint32_t group_active_slot = 0;
    uint32_t raw_mask_result_base = 0;
};

// The dispatcher's basic blocks, one switch case candidate each, in program order.
struct DispatchBlocks {
    std::vector<uint32_t> starts;
    std::unordered_map<uint32_t, uint32_t> block_for_pc;
    std::vector<std::vector<uint32_t>> successors;
    std::vector<std::unordered_set<int>> scalar_writes;
    std::vector<std::set<int>> vector_writes, vector_reads;
};

// The registers that live in Function variables between cases.
struct DispatchRegisters {
    std::set<int> vregs, sregs;
    std::set<int> static_mask_keys;   // SGPRs some instruction writes as a mask
    int max_observable_vgpr = 0;
    std::set<int> direct_descriptor_sregs;
};

// Which SGPRs may hold an entry-M0 token (#3133, #3308): over the whole stream, and per block.
struct EntryM0Tokens {
    std::set<int> may_hold;
    std::set<int> inherited;
    std::vector<std::set<int>> in;
    std::vector<bool> reachable;
};

struct DispatchPlan {
    DispatchShape shape;
    ServicePlan services;
    ScratchLayout scratch;
    DispatchBlocks blocks;
    DispatchRegisters registers;
    EntryM0Tokens entry_m0;
};

// Logs the terminal diagnostic of a refused region. Always returns false.
bool reject_cfg(const SpirvCompute& b, uint32_t pc, const char* reason);

// Each step returns false when the region is refused, after logging why where a reason exists.
bool plan_shape(const SpirvCompute& b, const DispatchRequest& request, bool quad_or_present,
                DispatchShape& shape);
bool plan_services(const SpirvCompute& b, const DispatchRequest& request,
                   const DispatchShape& shape, const ServiceRecognizers& recognize,
                   const ComputeDppQuadOrService& quad_or, const PacketRawMasks& packet_raw_masks,
                   ServicePlan& services);
ScratchLayout plan_scratch(const SpirvCompute& b, const DispatchShape& shape,
                           const ServicePlan& services, bool packet_definedness);
std::set<int> find_static_mask_keys(const std::vector<Rdna2Inst>& ins, const RegState& initial,
                                    const DispatchShape& shape);
// Leaves blocks.starts empty when the region has no usable first block.
DispatchBlocks plan_blocks(const SpirvCompute& b, const DispatchRequest& request,
                           const DispatchShape& shape, const ServicePlan& services,
                           const ServiceRecognizers& recognize, const DispatchRegisters& registers);
void plan_registers(const SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                    const DispatchShape& shape, DispatchRegisters& registers);
EntryM0Tokens plan_entry_m0_tokens(const std::vector<Rdna2Inst>& ins, const RegState& initial,
                                   const DispatchBlocks& blocks);

}   // namespace prosper::gpu::dispatcher
