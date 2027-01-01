// lane_shuffles.cpp -- DS_SWIZZLE_B32, DS_BPERMUTE_B32 and DS_PERMUTE_B32 as synchronized events.
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"

namespace prosper::gpu::dispatcher {

void SwizzleService::declare(DispatchEmission& e) {
    pending_var = e.bool_var();
    active_var = e.bool_var();
    source_var = e.word_var();
    source_lane_var = e.word_var();
    dst_var = e.word_var();
}

void SwizzleService::initialize(const DispatchEmission& e) const {
    e.b.store_function(source_var, e.zero);
    e.b.store_function(source_lane_var, e.zero);
    e.b.store_function(dst_var, e.zero);
}

void SwizzleService::reset(const DispatchEmission& e) const {
    e.b.store_function(pending_var, e.no);
    e.b.store_function(active_var, e.no);
}

bool SwizzleService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    if (!services.swizzle_pcs.contains(in.pc)) return false;
    uint32_t source_lane = 0;
    if (!b.ds_swizzle_source_lane(in.literal, &source_lane)) return false;
    b.store_function(pending_var, e.yes);
    b.store_function(active_var, state.exec);
    b.store_function(source_var, vgpr_or_zero(e, state, in, in.src[0].value));
    b.store_function(source_lane_var, source_lane);
    b.store_function(dst_var, b.uconst(static_cast<uint32_t>(in.dst.value)));
    return true;
}

// DS_SWIZZLE common phase. The dispatcher cases only publish source data and a lane selector;
// every invocation executes the actual subgroup gathers here in uniform control flow. This is
// required even though the instruction does not touch LDS: subgroup operations in a divergent
// switch arm would have undefined participation on Vulkan.
void SwizzleService::emit_phase(DispatchEmission& e) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    if (services.swizzle_pcs.empty()) return;
    const uint32_t pending = b.load_function(b.t_bool, pending_var);
    const uint32_t active = b.load_function(b.t_bool, active_var);
    const uint32_t lane = b.load_function(b.t_u32, source_lane_var);
    const uint32_t value = b.subgroup_shuffle(b.load_function(b.t_u32, source_var), lane);
    const uint32_t source_active_word = b.sel(b.land(pending, active), b.uconst(1), e.zero);
    const uint32_t source_active =
        b.ucmp(Op_INotEqual, b.subgroup_shuffle(source_active_word, lane), e.zero);
    const uint32_t result = b.sel(source_active, value, e.zero);
    const uint32_t dst = b.load_function(b.t_u32, dst_var);
    const uint32_t write = b.land(pending, active);
    store_vector_result(e, pending, write, dst, result);
}

void BpermuteService::declare(DispatchEmission& e) {
    present = !e.plan.services.bpermute_event_for_pc.empty();
    if (!present) return;
    pending_var = e.bool_var();
    active_var = e.bool_var();
    address_var = e.word_var();
    source_var = e.word_var();
    offset_var = e.word_var();
    event_var = e.word_var();
    dst_var = e.word_var();
    if (e.plan.services.scatters_lanes && e.plan.services.gathers_lanes) scatter_var = e.bool_var();
}

void BpermuteService::initialize(const DispatchEmission& e) const {
    if (!present) return;
    if (scatter_var) e.b.store_function(scatter_var, e.no);
    e.b.store_function(address_var, e.zero);
    e.b.store_function(source_var, e.zero);
    e.b.store_function(offset_var, e.zero);
    e.b.store_function(event_var, e.zero);
    e.b.store_function(dst_var, e.zero);
}

void BpermuteService::reset(const DispatchEmission& e) const {
    if (!present) return;
    e.b.store_function(pending_var, e.no);
    e.b.store_function(active_var, e.no);
    e.b.store_function(event_var, e.zero);
}

bool BpermuteService::publish(DispatchEmission& e, RegState& state, const Rdna2Inst& in) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto event = services.bpermute_event_for_pc.find(in.pc);
    if (event == services.bpermute_event_for_pc.end() || !b.is_compute || in.ds_gds ||
        (b.native_subgroup_size && b.native_subgroup_size != b.wave_size))
        return reject_cfg(b, in.pc, "ds-bpermute-native-wave-contract");
    // Publish lane-local operands in the selected case. The actual gathers run after the
    // switch merge, where every physical invocation participates in uniform control flow.
    b.store_function(pending_var, e.yes);
    b.store_function(active_var, state.exec);
    b.store_function(address_var, vgpr_or_zero(e, state, in, in.src[0].value));
    b.store_function(source_var, vgpr_or_zero(e, state, in, in.src[1].value));
    b.store_function(offset_var, b.uconst(in.literal));
    if (scatter_var) b.store_function(scatter_var, in.opcode == kDsOpcodePermuteB32 ? e.yes : e.no);
    b.store_function(event_var, b.uconst(event->second));
    b.store_function(dst_var, b.uconst(static_cast<uint32_t>(in.dst.value)));
    return true;
}

// DS_BPERMUTE common phase. Even the exact native dispatcher publishes operands in its switch
// case and performs subgroup gathers here: keeping all lanes at one structurally uniform merge
// avoids implementation-dependent participation in a case arm. Static event tags accompany
// DATA0 and EXEC so adjacent BPERMUTE sites cannot consume one another's mailbox values.
void BpermuteService::emit_phase(DispatchEmission& e) const {
    auto& b = e.b;
    const auto& services = e.plan.services;
    const auto& scratch = e.plan.scratch;
    if (!present) return;
    const uint32_t pending = b.load_function(b.t_bool, pending_var);
    const uint32_t active = b.load_function(b.t_bool, active_var);
    const uint32_t event = b.load_function(b.t_u32, event_var);
    const auto gathered = [&] {
        return services.has_portable_compute_bpermute
                   ? b.portable_ds_bpermute_b32(
                         b.load_function(b.t_u32, address_var),
                         b.load_function(b.t_u32, source_var), b.land(pending, active),
                         b.load_function(b.t_u32, offset_var), event, scratch.dpp_metadata_base)
                   : b.ds_bpermute_b32(b.load_function(b.t_u32, address_var),
                                       b.load_function(b.t_u32, source_var),
                                       b.land(pending, active),
                                       b.load_function(b.t_u32, offset_var), event);
    };
    const auto scattered = [&] {
        return b.ds_permute_b32(b.load_function(b.t_u32, address_var),
                                b.load_function(b.t_u32, source_var), b.land(pending, active),
                                b.load_function(b.t_u32, offset_var), event);
    };
    uint32_t result = 0;
    if (scatter_var)
        result = b.sel(b.load_function(b.t_bool, scatter_var), scattered(), gathered());
    else
        result = services.scatters_lanes ? scattered() : gathered();
    const uint32_t dst = b.load_function(b.t_u32, dst_var);
    const uint32_t write = b.land(pending, active);
    store_vector_result(e, pending, write, dst, result);
}

}   // namespace prosper::gpu::dispatcher
