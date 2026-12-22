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

#include <array>
#include <cstdint>

namespace prosper::gpu::dispatcher {

// Writes `result` to VGPR `dst` where `write` holds. A VGPR definition ends the scalar lane-spill
// lifetimes at that register even where EXEC suppresses the data write, so those follow `pending`.
void store_vector_result(DispatchEmission& e, uint32_t pending, uint32_t write, uint32_t dst,
                         uint32_t result);
// The same end of lifetime inside a case, when the case itself writes VGPR `dst`.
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

// DS_BPERMUTE_B32: a case publishes its data, target address and event tag.
struct BpermuteService {
    bool present = false;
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

struct CrossLaneServices {
    SwizzleService swizzle;
    BpermuteService bpermute;
    FragmentDppMinRowShrService dpp_min_row_shr;
    DppRowShrService dpp_row_shr;
    DppRowRor8Service dpp_row_ror8;
    LdsStoreService lds_store;
    LdsFMinMaxService lds_fminmax;
};

}   // namespace prosper::gpu::dispatcher
