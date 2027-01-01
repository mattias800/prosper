// dispatch_plan.hpp -- everything the CFG dispatcher decides before it emits its loop.
// The plan is plain data. Emission reads it and never writes it.
#pragma once

#include "gpu/recompiler/diagnostics_enabled.hpp"
#include "gpu/recompiler/dispatcher/dispatch_facts.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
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
    // s_barrier parks a wave until every wave of the workgroup that still runs is parked. False
    // where one case holds the whole workgroup, and in a phase between two barriers.
    bool has_guest_barrier = false;
    bool direct_dispatch = false;   // no synchronized common phases after the switch
    uint32_t end_pc = UINT32_MAX;
    uint32_t wave_count = 0;
    uint32_t padded_lanes = 0;
};

// pc -> 1-based event of one service, plus the registers its common phase may write.
using EventForPc = std::unordered_map<uint32_t, uint32_t>;

struct ServicePlan {
    // The services this dispatcher synchronizes: the service predicate that SplitPolicy carries
    // into build_guest_cfg (IR_CONTROL_FLOW_PLAN step 5).
    std::unordered_set<uint32_t> service_pcs;
    std::unordered_set<uint32_t> lockstep_pcs;   // begin a block only to order LDS accesses
    std::unordered_set<uint32_t> native_b32_mask_scc_vote_pcs, b64_mask_scc_vote_pcs;
    EventForPc mbcnt_event_for_pc, append_event_for_pc;   // 0-based, unlike the others
    bool has_gds_append = false, has_lds_append = false;
    std::unordered_set<uint32_t> swizzle_pcs;
    EventForPc bpermute_event_for_pc;   // DS_PERMUTE_B32 as well
    bool scatters_lanes = false, gathers_lanes = false;   // which of the two there are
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
    bool vcc_half_moves = false;   // a V_MOV_B32 of a VCC half is among those events
    std::unordered_set<uint32_t> portable_mask_shift_pcs;
    std::set<int> portable_mask_shift_dsts;   // the first register of each pair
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
    ir::cfg::GuestCfg cfg;   // the graph; `starts` and `successors` are read from it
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

// Fragment scalar PCs are lane-local in the dispatcher.  A saved-mask pair comparison must
// nevertheless vote over every lane in the guest wave, including lanes currently executing a
// different switch case.  Give every proven static comparison an identity and retain its exact
// operands/polarity for the uniform common-phase votes emitted after the switch.
struct SavedMaskPairCompareEvent {
    int first = -1;
    int second = -1;
    uint32_t opcode = 0;
};

struct SavedMaskPairEvents {
    EventForPc event_for_pc;
    std::vector<SavedMaskPairCompareEvent> events;
};

// Switch cases: chains of blocks that one case emits in sequence.
struct DispatchGroups {
    std::vector<std::vector<uint32_t>> blocks;
    std::vector<uint32_t> dispatch_for_block;   // UINT32_MAX: unreachable, no case
    std::vector<std::set<int>> vector_reads, vector_writes;
    std::vector<std::unordered_set<int>> scalar_writes;
    // Forward MAY-write set at each block entry; decides whether an entry-time descriptor is stale.
    std::vector<std::unordered_set<int>> scalar_may_write_in;
    std::vector<bool> scalar_reachable;
};

// Saved mask pairs and scalar-spill lane slots, which have their own value domains.
struct MaskStorage {
    std::set<int> mask_keys;   // SGPRs with a Bool variable
    std::set<int> mask_half_alias_keys;   // SGPRs with a reloaded mask-half Bool variable
    // A physical spill lane may be recycled between scalar-data and wave-mask lifetimes. Persist
    // both domains across dispatcher blocks; v_readlane retains both destination views when both
    // are present, and the statically typed consumer selects the representation it needs.
    std::set<std::pair<int, int>> lane_slots, mask_lane_slots;   // (VGPR, lane)
    std::set<int> spill_vgprs;
    std::unordered_set<int> terminal_invalidated_vgpr_lane_slots;
    // By block: the lane slots that an ordinary write of their VGPR may have ended since the last
    // V_WRITELANE of that lane. Nothing reads one before the next.
    std::vector<std::set<std::pair<int, int>>> ended_spills;
    // By block: the lane slots that no V_WRITELANE has reached yet on any path. Their VGPR still holds
    // whatever it held before the program spilled to it, and is read as the vector it is.
    std::vector<std::set<std::pair<int, int>>> unwritten_spills;
    // By block: the slots that only some paths wrote and that hold a genuine word on the others too. No
    // variable has that word.
    std::vector<std::set<std::pair<int, int>>> partly_written_spills;
};

// ADDTID spill slots of a Wave64 pixel shader that a case may reload after another case, or an
// earlier run of the same one, spilled them. Named by the offset of the instruction: the facts keep a
// slot only while M0 does not change. Every other slot lives in RegState within one case.
struct AddtidSlots {
    std::set<uint32_t> offsets;   // slots with a Function variable
    std::vector<std::set<uint32_t>> used, spilled;   // by case
    // Reloads that nothing earlier in their case spilled for and that PcValidity does not answer. One
    // that a spill precedes is asked at the reload (addtid_reload_is_spilled): the spill may have
    // reached fewer lanes.
    std::unordered_set<uint32_t> unproven_reloads;
};

struct DispatchPlan {
    DispatchShape shape;
    ServicePlan services;
    ScratchLayout scratch;
    DispatchBlocks blocks;
    DispatchRegisters registers;
    EntryM0Tokens entry_m0;
    DispatchTags tags;
    DispatchValidity validity;
    SavedMaskPairEvents saved_mask_pairs;
    DispatchGroups groups;
    MaskStorage storage;
    AddtidSlots addtid_slots;
    // loaded_buffer_keys: what a case's own code cannot tell, since the load may be in another case.
    std::map<uint32_t, uint32_t> buffer_keys;
};

inline bool is_guest_barrier(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP && in.opcode == 0x0a;
}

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
                           const DispatchRegisters& registers);
void plan_registers(const SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                    const DispatchShape& shape, DispatchRegisters& registers);
EntryM0Tokens plan_entry_m0_tokens(const std::vector<Rdna2Inst>& ins, const RegState& initial,
                                   const DispatchBlocks& blocks);
// Fills `plan.tags` and `plan.validity`, then puts the per-pc parts that emit_alu reads on the
// builder. That is the builder's only change here.
bool plan_facts(SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                const ServiceRecognizers& recognize, const ComputeDppQuadOrService& quad_or,
                const PacketRawMasks& packet_raw_masks, DispatchPlan& plan);
// The Wave64 B32 writes of one VCC word whose sources PcValidity::vcc_b32_* answer for.
bool writes_vcc_word_as_scalar(const Rdna2Inst& in);
SavedMaskPairEvents plan_saved_mask_pair_events(const SpirvCompute& b,
                                                const std::vector<Rdna2Inst>& ins,
                                                const ServiceRecognizers& recognize,
                                                const PcValidity& proofs);
DispatchGroups plan_groups(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                           const RegState& initial, const ServiceRecognizers& recognize,
                           const ComputeDppQuadOrService& quad_or,
                           const PacketRawMasks& packet_raw_masks, const DispatchPlan& plan);
bool plan_mask_storage(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                       const RegState& initial, DispatchPlan& plan);
AddtidSlots plan_addtid_slots(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                              const DispatchPlan& plan);

}   // namespace prosper::gpu::dispatcher
