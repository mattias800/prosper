// cross_lane_services.hpp -- the operations a dispatcher case cannot finish by itself.
//
// Such an operation reads other lanes, and lanes may be parked at different guest blocks. So the
// case only publishes its operands into the service's mailbox, a set of Function variables, and
// every invocation runs the service's common phase after the switch merge, in uniform control flow.
//
//   declare      creates the mailbox variables.
//   initialize   stores once, before the loop.
//   reset        stores at the start of every iteration, so an old event is never served twice.
//   publish      runs inside the case, and refuses an operand it cannot prove.
//   emit_phase   does the work and writes the persisted registers.
//
// `present` is false when the region has no such site; then nothing at all is emitted.
#pragma once

#include "gpu/recompiler/dispatcher/dispatch_emission.hpp"
#include "gpu/recompiler/ir/cfg/service_census.hpp"

#include <array>
#include <cstdint>
#include <set>

namespace prosper::gpu {
struct PacketRawMasks;
}

namespace prosper::gpu::dispatcher {

// Where an invocation sits in the workgroup, in guest terms (SPIR-V ids).
struct WavePosition {
    uint32_t wave = 0, lane = 0;
};
WavePosition wave_position(SpirvCompute& b);

// Writes `result` to VGPR `dst` where `write` holds. A VGPR definition ends the scalar lane-spill
// lifetimes at that register even where EXEC suppresses the data write, so those follow `pending`.
void store_vector_result(DispatchEmission& e, uint32_t pending, uint32_t write, uint32_t dst,
                         uint32_t result);
// Writes a wave-uniform scalar to SGPR `dst`, one of `destinations`, in every lane of the wave, and
// ends the saved-mask lifetimes that overlap it.
bool store_scalar_wave_result(DispatchEmission& e, uint32_t pending, uint32_t dst, uint32_t result,
                              const std::set<int>& destinations, const char* missing_destination);
// Ends the lane-spill lifetimes of VGPR `dst` inside a case that writes it directly.
void end_lane_slots(const DispatchEmission& e, RegState& state, int dst);

// DS_SWIZZLE_B32: a case publishes its data and a lane selector.
struct SwizzleService {
    uint32_t pending_var = 0;
    uint32_t active_var = 0;
    uint32_t source_var = 0;
    uint32_t source_lane_var = 0;
    uint32_t dst_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    void emit_phase(DispatchEmission& e) const;
};

// DS_BPERMUTE_B32 and DS_PERMUTE_B32: a case publishes its data, lane address and event tag.
struct BpermuteService {
    bool present = false;
    uint32_t scatter_var = 0;   // the pending one is DS_PERMUTE_B32; only where both are used
    uint32_t pending_var = 0;
    uint32_t active_var = 0;
    uint32_t address_var = 0;
    uint32_t source_var = 0;
    uint32_t offset_var = 0;
    uint32_t event_var = 0;
    uint32_t dst_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    void emit_phase(DispatchEmission& e) const;
};

// Fragment V_MIN_U32 with DPP ROW_SHR.
struct FragmentDppMinRowShrService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t active_var = 0;
    uint32_t source_var = 0;
    uint32_t amount_var = 0;
    uint32_t dst_var = 0;
    uint32_t event_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    bool emit_phase(DispatchEmission& e) const;
};

// Compute V_ADD_NC_U32 / V_MAX_U32 / V_OR_B32 with DPP ROW_SHR. An exact native subgroup resolves
// it in the case.
struct DppRowShrService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t active_var = 0;
    uint32_t source_var = 0;
    uint32_t amount_var = 0;
    uint32_t dst_var = 0;
    uint32_t event_var = 0;
    uint32_t maximum_var = 0;
    uint32_t or_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    bool emit_phase(DispatchEmission& e) const;
};

// Compute DPP ROW_ROR:8 and the other in-row XOR strides. Native subgroups resolve it in the case.
struct DppRowRor8Service {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t active_var = 0;
    uint32_t src0_var = 0;
    uint32_t src1_var = 0;
    uint32_t op_var = 0;
    uint32_t dst_var = 0;
    uint32_t event_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    bool emit_phase(DispatchEmission& e) const;
};

// V_ADD with a DPP row mask reads no other lane, so it needs no mailbox and no common phase.
bool emit_dpp_add_row_mask(DispatchEmission& e, RegState& state, const Rdna2Inst& in);

// One DS_WRITE packet, performed as ordered atomic exchanges.
struct LdsStoreService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t active_var = 0;
    uint32_t count_var = 0;
    std::array<uint32_t, 4> idx_vars{}, value_vars{};

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    void emit_phase(DispatchEmission& e) const;
};

// DS_MIN_F32 / DS_MAX_F32.
struct LdsFMinMaxService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t active_var = 0;
    uint32_t min_var = 0;
    uint32_t idx_var = 0;
    uint32_t value_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    void emit_phase(DispatchEmission& e) const;
};

// V_MBCNT_LO/HI_U32: counts the mask bits of lower lanes. Native subgroups resolve it in the case.
struct MbcntService {
    uint32_t pending_var = 0;
    uint32_t mask_var = 0;
    uint32_t low_var = 0;
    uint32_t write_var = 0;
    uint32_t event_var = 0;
    uint32_t acc_var = 0;
    uint32_t dst_var = 0;
    uint32_t sum_var = 0;

    void declare(DispatchEmission& e);
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    void emit_phase(DispatchEmission& e, const WavePosition& at) const;
};

// DS_APPEND / DS_CONSUME on LDS or GDS: one atomic per wave, by popcount(EXEC). Native subgroups
// resolve it in the case.
struct AppendService {
    uint32_t pending_var = 0;
    uint32_t active_var = 0;
    uint32_t event_var = 0;
    uint32_t consume_var = 0;
    uint32_t gds_var = 0;
    uint32_t idx_var = 0;
    uint32_t dst_var = 0;
    uint32_t count_var = 0;

    void declare(DispatchEmission& e);
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    void emit_phase(DispatchEmission& e, const WavePosition& at) const;
};

// S_WQM_B64 where a quad's lanes are separate workers: a fragment packet, and portable compute.
struct PacketWqmService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t source_var = 0;
    uint32_t event_var = 0;
    uint32_t dst_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in,
                 PacketRawMasks& raw_masks) const;
    bool emit_phase(DispatchEmission& e) const;
};

// S_BCNT1_I32_B64 / S_FF1_I32_B64 of a saved wave mask.
struct MaskReductionService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t mask_var = 0;
    uint32_t event_var = 0;
    uint32_t count_var = 0;
    uint32_t dst_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    bool emit_phase(DispatchEmission& e, const WavePosition& at) const;
};

// A vector 64-bit shift of a wave mask (mask_shifts.cpp).
struct MaskShiftService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t mask_var = 0;
    uint32_t write_var = 0;
    uint32_t count_var = 0;
    uint32_t opcode_var = 0;
    uint32_t dst_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    // The predicate the instruction shifts, or 0 if its operand is no lane mask here.
    static uint32_t mask_of(const RegState& state, const Rdna2Inst& in);
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    bool emit_phase(DispatchEmission& e, const WavePosition& at) const;
};

// V_FFBH_U32 of one 32-bit half of a saved wave mask.
struct MaskFfbhService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t mask_var = 0;
    uint32_t write_var = 0;
    uint32_t event_var = 0;
    uint32_t half_var = 0;
    uint32_t dst_var = 0;
    uint32_t move_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    bool emit_phase(DispatchEmission& e, const WavePosition& at) const;
};

// V_READFIRSTLANE_B32.
struct ReadfirstlaneService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t exec_var = 0;
    uint32_t source_var = 0;
    uint32_t event_var = 0;
    uint32_t dst_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    bool emit_phase(DispatchEmission& e, const WavePosition& at) const;
};

// V_READLANE_B32 with a scalar selector.
struct ReadlaneService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t source_var = 0;
    uint32_t selector_var = 0;
    uint32_t dst_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const;
    bool emit_phase(DispatchEmission& e) const;
};

// The wave-wide any() of one bit: a scalar branch on VCC or EXEC, or a whole-mask compare. Its phase
// also reduces workgroup liveness, which decides whether the dispatcher loop goes on.
struct WaveVoteService {
    uint32_t pending_var = 0;
    uint32_t value_var = 0;
    uint32_t invert_var = 0;
    uint32_t to_scc_var = 0;
    uint32_t to_vcc_var = 0;
    uint32_t taken_var = 0;
    uint32_t next_var = 0;

    void declare(DispatchEmission& e);
    void reset(const DispatchEmission& e) const;
    // `invert` selects !any().
    void publish_scc(DispatchEmission& e, uint32_t value, bool invert) const;
    void publish_vcc(DispatchEmission& e, uint32_t value, bool invert) const;
    // `taken` and `next` are switch cases.
    void publish_branch(DispatchEmission& e, uint32_t value, bool invert, uint32_t taken,
                        uint32_t next) const;
    // Returns the Bool "some wave of this workgroup is still running".
    uint32_t emit_phase(DispatchEmission& e) const;

private:
    void publish(DispatchEmission& e, uint32_t value, bool invert) const;
    void store_outcome(DispatchEmission& e, uint32_t pending, uint32_t wave_index) const;
};

// S_CMP_EQ/LG_U64 of two saved masks. Only fragments need the mailbox; compute votes instead.
struct SavedMaskPairService {
    bool present = false;
    uint32_t pending_var = 0;
    uint32_t event_var = 0;

    void declare(DispatchEmission& e);
    void initialize(const DispatchEmission& e) const;
    void reset(const DispatchEmission& e) const;
    bool publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in,
                 const WaveVoteService& votes) const;
    bool emit_phase(DispatchEmission& e) const;
};

// Whole-mask compares: SCC or VCC becomes any(mask), or its inverse. Exact subgroups and fragments
// vote inside the case; the portable form publishes to `votes`.
bool mask_zero_compare_is_proven(const DispatchEmission& e, const Rdna2Inst& in);
// The mask's Bool for this lane, or 0 when the case holds none.
uint32_t mask_zero_compare_value(const SpirvCompute& b, const RegState& state, int source);
bool emit_mask_zero_compare(DispatchEmission& e, const WaveVoteService& votes, RegState& state,
                            const Rdna2Inst& in);
bool emit_exec_saved_mask_compare(DispatchEmission& e, const WaveVoteService& votes,
                                  RegState& state, const Rdna2Inst& in);
bool emit_vopc_mask_zero_compare(DispatchEmission& e, const WaveVoteService& votes, RegState& state,
                                 const Rdna2Inst& in);
bool emit_b64_mask_scc_vote(DispatchEmission& e, const WaveVoteService& votes, RegState& state,
                            const Rdna2Inst& in);

struct CrossLaneServices {
    // These two own their variables and predate this folder.
    ComputeDppQuadOrService& quad_or;
    PacketRawMasks& raw_masks;

    WaveVoteService votes;
    MbcntService mbcnt;
    AppendService append;
    SwizzleService swizzle;
    BpermuteService bpermute;
    SavedMaskPairService saved_mask_pairs;
    FragmentDppMinRowShrService dpp_min_row_shr;
    DppRowShrService dpp_row_shr;
    DppRowRor8Service dpp_row_ror8;
    LdsStoreService lds_store;
    LdsFMinMaxService lds_fminmax;
    PacketWqmService packet_wqm;
    MaskReductionService mask_reduction;
    MaskFfbhService mask_ffbh;
    MaskShiftService mask_shift;
    ReadlaneService readlane;
    ReadfirstlaneService readfirstlane;

    void declare(DispatchEmission& e);
    void initialize(DispatchEmission& e) const;
    void reset(DispatchEmission& e) const;
    // Phases built from subgroup operations. Every kind of dispatcher runs them.
    bool emit_subgroup_phases(DispatchEmission& e) const;
    // The one of them that a compute group ending in a service of `kind` needs, for a region that
    // has no common point after the group; nothing for a kind the group resolved itself.
    void emit_subgroup_phase(DispatchEmission& e, ir::cfg::ServiceKind kind) const;
    // Phases built from Workgroup scratch and barriers, for a dispatcher whose guest wave is not one
    // exact host subgroup. `group_active` becomes the Bool "keep looping".
    bool emit_workgroup_phases(DispatchEmission& e, uint32_t& group_active) const;
};

}   // namespace prosper::gpu::dispatcher
