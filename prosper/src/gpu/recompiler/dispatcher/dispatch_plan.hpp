// dispatch_plan.hpp -- everything the CFG dispatcher decides before it emits its loop.
// The plan is plain data. Emission reads it and never writes it.
#pragma once

#include "gpu/recompiler/diagnostics_enabled.hpp"
#include "gpu/recompiler/rdna2_barrier_mask_halves.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_spill_slot_domain.hpp"
#include "gpu/recompiler/rdna2_spilled_mask_halves.hpp"
#include "gpu/recompiler/rdna2_wave32_dispatch_words.hpp"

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

// What is proven about one Wave64 block at its entry. MUST facts hold on every path.
struct Wave64BlockFacts {
    // Wave64 dispatcher Bool variables hold values, not lifetime tags: this MUST set of live B64
    // masks is the separate tag load_state needs before it rebuilds a saved-mask entry.
    std::set<int> masks;
    // Pairs that are a mask on some paths and data on others, until a definite overwrite.
    std::set<int> ambiguous;
    // A mask/scalar join poisons the physical pair, but a later definite B32 write still makes the
    // addressed scalar word safe to consume. Track those post-conflict scalar definitions with a
    // separate MUST fact: the other half remains ambiguous until it too is definitely replaced.
    // This matters for GTA V's scalar scratch in VCC/ordinary mask pairs, where readfirstlane,
    // SMEM, or a B32 scalar ALU defines one half before a one-dword VALU/SALU consumer.
    std::set<int> scalar_words;
    // Words that hold an entry-M0 token (`s_mov_b32 sN, m0`, #3133) on every path, i.e. a definite
    // NON-mask definition that carries no value. It is deliberately NOT a scalar word: `load_state`
    // would then reload the Function variable's zero placeholder as data (the silent fabrication
    // #3308/#3312 record). Its one consumer is the restore `s_mov_b32 m0, sN`, which the emitter
    // lowers by consuming the token without reading a value, so that read cannot pick up the wrong
    // domain of an ambiguous pair. Any other write of the word ends the fact.
    std::set<int> m0_tokens;
    // Words a V_READLANE may have written last (a MAY fact, joined by union). See
    // Wave64MaskFacts::scalar_data_writelane_pcs.
    std::set<int> readlane_words;
    // Which saved-mask half each spill slot and reloaded SGPR holds (rdna2_spilled_mask_halves),
    // so `s_mov_b64 dst, s[N:N+1]` over both reloaded halves of one mask stays a mask. Tracked only
    // with an exact native Wave64 subgroup, where that move also materializes the ballot words.
    SpilledMaskHalves halves;
    SpillSlotDomains slot_domains;
    // Dispatcher Function variables persist SCC's Boolean value but not whether that value is an
    // architectural SCC or the false placeholder stored for an unrepresentable wave-mask result.
    // Carry a separate CFG MUST-validity bit and use it both for scalar-word provenance and when
    // reconstructing RegState at each dispatcher case.
    bool scalar_scc = false;
    bool operator==(const Wave64BlockFacts&) const = default;
};

struct Wave64MaskFacts {
    std::vector<Wave64BlockFacts> in;
    std::vector<bool> reachable;
    // Reads whose mask operand is a live MUST mask at that instruction.
    std::unordered_set<uint32_t> mask_zero_compare_pcs, exec_saved_compare_pcs;
    std::unordered_set<uint32_t> mask_reduction_pcs;
    std::unordered_map<uint32_t, int> mbcnt_mask_root_for_pc;
    // Branches whose SCC is a genuine architectural SCC on every path.
    std::unordered_set<uint32_t> scalar_scc_branch_pcs;
    // MUST DATA at the write, including retained native words beside a Bool. Untyped READLANE
    // cannot provide this fact: its scalar storage may be the mask slot's uint placeholder.
    std::unordered_set<uint32_t> scalar_data_writelane_pcs;
    std::unordered_set<uint32_t> mask_writelane_pcs;
    std::set<int> spill_mask_keys;   // static mask keys plus every compute V_READLANE result
    bool track_active_vectors = false;
    std::map<uint32_t, std::set<int>> active_vectors_after;
};

// Per-pc proofs that emit_alu reads off the builder. plan_facts collects them here and hands them
// over once (publish_emitter_proofs), so nothing else in the dispatcher writes them.
struct EmitterPcProofs {
    // B32 writes of one VCC word: both sources are scalar data; and the other VCC word is too.
    std::unordered_set<uint32_t> vcc_b32_scalar_result_pcs, vcc_b32_scalar_pair_pcs;
    std::unordered_set<uint32_t> vcc_pack_scalar_pair_pcs, vcc_bfe_u64_scalar_result_pcs;
    // V_READLANE sites that reload one known half of a saved mask, and the V_WRITELANE sites that
    // store one: from an SGPR that was itself reloaded, or as the high dword of a live pair.
    std::unordered_map<uint32_t, uint32_t> wave64_mask_readlane_half_for_pc;
    std::unordered_set<uint32_t> wave64_mask_writelane_alias_pcs;
    std::unordered_set<uint32_t> wave64_mask_high_half_writelane_pcs;
};

// Every value-domain fact emission relies on. This is the part of the plan that a validity analysis
// over the IR replaces: nothing else in the plan depends on it except the mask and lane storage.
struct DispatchFacts {
    Wave32DispatchWords wave32_words{0};
    std::unordered_set<uint32_t> saved_mask_pair_compare_pcs;
    // Which Wave64 mask half each reloaded SGPR holds (rdna2_mask_half_alias.hpp).
    std::vector<std::map<int, uint32_t>> wave64_mask_half_sreg_in;
    std::vector<bool> wave64_mask_half_reachable;
    PhysicalMaskHalfSlots terminal_mask_half_slots;
    Wave64MaskFacts wave64;
    EmitterPcProofs emitter_proofs;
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
};

struct DispatchPlan {
    DispatchShape shape;
    ServicePlan services;
    ScratchLayout scratch;
    DispatchBlocks blocks;
    DispatchRegisters registers;
    EntryM0Tokens entry_m0;
    DispatchFacts facts;
    SavedMaskPairEvents saved_mask_pairs;
    DispatchGroups groups;
    MaskStorage storage;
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
// Runs the mask-domain analyses, then puts `facts.emitter_proofs` on the builder. That is the
// builder's only change here.
bool plan_facts(SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                const ServiceRecognizers& recognize, const ComputeDppQuadOrService& quad_or,
                const PacketRawMasks& packet_raw_masks, DispatchPlan& plan);
// The Wave64 B32 writes of one VCC word whose sources EmitterPcProofs answers for.
bool writes_vcc_word_as_scalar(const Rdna2Inst& in);
bool solve_wave64_mask_facts(const SpirvCompute& b, const DispatchRequest& request,
                             const RegState& initial, const ServiceRecognizers& recognize,
                             const ComputeDppQuadOrService& quad_or,
                             const PacketRawMasks& packet_raw_masks, DispatchPlan& plan);
SavedMaskPairEvents plan_saved_mask_pair_events(const SpirvCompute& b,
                                                const std::vector<Rdna2Inst>& ins,
                                                const ServiceRecognizers& recognize,
                                                const DispatchFacts& facts);
DispatchGroups plan_groups(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                           const RegState& initial, const ServiceRecognizers& recognize,
                           const ComputeDppQuadOrService& quad_or,
                           const PacketRawMasks& packet_raw_masks, const DispatchPlan& plan);
bool plan_mask_storage(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                       const RegState& initial, DispatchPlan& plan);

}   // namespace prosper::gpu::dispatcher
