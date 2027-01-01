// service_plan.cpp -- finds every cross-lane operation of a region and gives each one an event. The
// guest CFG ends a block at each of them (SplitPolicy::services).
#include "gpu/recompiler/compute_wave_route.hpp"
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/dispatcher/service_recognizers.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_cfg_readfirstlane.hpp"
#include "gpu/recompiler/rdna2_dpp_quad_or.hpp"
#include "gpu/recompiler/rdna2_dpp_row_ror8.hpp"
#include "gpu/recompiler/rdna2_dpp_row_shr.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/sopp_cfg.hpp"

#include <algorithm>
#include <utility>

namespace prosper::gpu::dispatcher {
namespace {

// Calls `found` with the mask logical that decides SCC for each scalar branch on it, walking back
// over instructions that leave SCC alone. SCC at a block's entry can come from several
// predecessors, so the walk ends there.
template <typename IsLogical, typename Found>
void for_each_scc_branch_logical(const std::vector<Rdna2Inst>& ins, const DispatchShape& shape,
                                 const ServiceRecognizers& recognize, const IsLogical& is_logical,
                                 const Found& found) {
    std::unordered_set<uint32_t> block_starts{ins.front().pc};
    for (size_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& terminator = ins[i];
        if (!recognize.cfg_terminator(terminator)) continue;
        if (terminator.fmt == Rdna2Format::SOPP && terminator.opcode >= 0x02 &&
            terminator.opcode <= 0x09 && terminator.opcode != 0x03) {
            const uint32_t target = scalar_branch_target(terminator);
            if (target <= shape.end_pc) block_starts.insert(target);
        }
        if (i + 1 < ins.size() && ins[i + 1].pc <= shape.end_pc) block_starts.insert(ins[i + 1].pc);
    }
    for (size_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& consumer = ins[i];
        if (consumer.is_end) break;
        if (consumer.fmt != Rdna2Format::SOPP ||
            (consumer.opcode != 0x04 && consumer.opcode != 0x05))
            continue;
        size_t block_begin = i;
        while (block_begin > 0 && !block_starts.contains(ins[block_begin].pc)) --block_begin;
        for (size_t j = i; j-- > block_begin;) {
            if (is_logical(ins[j])) {
                found(ins[j].pc);
                break;
            }
            if (!scalar_instruction_preserves_scc(ins[j])) break;
        }
    }
}

// A Wave32 B32 logical writes SCC=any(result mask). The ordinary lane-local emitter poisons
// that SCC because it cannot reduce a guest wave by itself. Inside an exact native dispatcher,
// however, every lane reaches the same switch case, and one exact subgroup vote at the logical
// gives a later branch its SCC. Only the last SCC writer before the branch votes; generated
// traversal kernels often chain several mask intersections and only the final result is live.
void find_native_b32_scc_votes(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                               const DispatchShape& shape, const ServiceRecognizers& recognize,
                               ServicePlan& services) {
    if (!b.native_subgroup_size || !shape.proven_wave32_masks) return;
    for_each_scc_branch_logical(
        ins, shape, recognize,
        [](const Rdna2Inst& in) {
            return in.fmt == Rdna2Format::SOP2 && sop2_is_b32_logical(in.opcode);
        },
        [&](uint32_t pc) { services.native_b32_mask_scc_vote_pcs.insert(pc); });
}

// A B64 mask logical writes SCC=(result mask != 0). It votes only when that SCC is consumed by a
// later scalar branch, which avoids a synchronized vote after every intermediate mask operation in
// branch-heavy kernels.
void find_b64_scc_votes(const std::vector<Rdna2Inst>& ins, const DispatchShape& shape,
                        const ServiceRecognizers& recognize, const PacketRawMasks& packet_raw_masks,
                        ServicePlan& services) {
    // Newly admitted packet SOP1 masks need real SCC even across a preserving MOV/dispatcher.
    services.b64_mask_scc_vote_pcs.insert(packet_raw_masks.scc_sites.begin(),
                                          packet_raw_masks.scc_sites.end());
    for_each_scc_branch_logical(
        ins, shape, recognize,
        [&](const Rdna2Inst& in) { return recognize.b64_mask_logical_opcode(in); },
        [&](uint32_t pc) { services.b64_mask_scc_vote_pcs.insert(pc); });
}

// Assigns events while the walk visits instructions in program order: event ids are 1-based and
// dense per service, and the two row-DPP services share one numbering.
class ServiceDiscovery {
public:
    ServiceDiscovery(const SpirvCompute& builder, const DispatchRequest& r, const DispatchShape& s,
                     const ServiceRecognizers& rec, const PacketRawMasks& raw, ServicePlan& out)
        : b(builder), request(r), shape(s), recognize(rec), packet_raw_masks(raw), services(out),
          ins(r.ins) {}
    bool run();

private:
    bool lane_shuffles(size_t i);
    void dpp_rows(size_t i);
    bool compare_result_reaches(size_t i) const;
    bool compares_reach(size_t i, int pair) const;
    void portable_masks(size_t i);
    bool readlanes(size_t i);
    bool synchronized_lds(size_t i);
    void lds_lockstep(size_t i);
    bool compares_and_branches(size_t i);

    const SpirvCompute& b;
    const DispatchRequest& request;
    const DispatchShape& shape;
    const ServiceRecognizers& recognize;
    const PacketRawMasks& packet_raw_masks;
    ServicePlan& services;
    const std::vector<Rdna2Inst>& ins;
    uint32_t next_compute_dpp_event = 1;
    bool lds_written = false, lds_read = false;   // since the last boundary lds_lockstep() added
    // A VGPR written by V_WRITELANE is a scalar spill array. Its lane slots must remain in one
    // dispatcher case so the exact slot lowering can resolve them; only ordinary VGPR lifetimes
    // use the synchronized generic readlane phase.
    std::set<int> writelane_spill_arrays;
};

bool ServiceDiscovery::lane_shuffles(size_t i) {
    const auto& in = ins[i];
    if (in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x365 || in.opcode == 0x366) &&
        !mbcnt_has_intrinsic_numeric_source(in)) {
        services.mbcnt_event_for_pc.emplace(
            in.pc, static_cast<uint32_t>(services.mbcnt_event_for_pc.size()));
        services.service_pcs.insert(in.pc);
    }
    if (in.fmt == Rdna2Format::DS && (in.opcode == 0x3d || in.opcode == 0x3e)) {
        services.append_event_for_pc.emplace(
            in.pc, static_cast<uint32_t>(services.append_event_for_pc.size()));
        if (in.ds_gds)
            services.has_gds_append = true;
        else
            services.has_lds_append = true;
        services.service_pcs.insert(in.pc);
    }
    if (in.fmt == Rdna2Format::DS && in.opcode == 0x35) {
        services.swizzle_pcs.insert(in.pc);
        services.service_pcs.insert(in.pc);
    }
    if (in.fmt == Rdna2Format::DS && ds_opcode_is_lane_permute(in.opcode)) {
        // The portable exchange only gathers.
        if (in.opcode == kDsOpcodePermuteB32 && !b.native_subgroup_size)
            return reject_cfg(b, in.pc, "ds-permute-needs-native-wave");
        (in.opcode == kDsOpcodePermuteB32 ? services.scatters_lanes : services.gathers_lanes) =
            true;
        if (!b.is_compute || in.ds_gds ||
            (b.native_subgroup_size && b.native_subgroup_size != b.wave_size))
            return reject_cfg(b, in.pc, "ds-bpermute-native-wave-contract");
        services.bpermute_event_for_pc.emplace(
            in.pc, static_cast<uint32_t>(services.bpermute_event_for_pc.size() + 1));
        services.service_pcs.insert(in.pc);
    }
    return true;
}

void ServiceDiscovery::dpp_rows(size_t i) {
    const auto& in = ins[i];
    if (recognize.fragment_dpp_min_row_shr(in)) {
        services.fragment_dpp_min_row_shr_pcs.insert(in.pc);
        services.fragment_dpp_min_event_for_pc.emplace(
            in.pc, static_cast<uint32_t>(services.fragment_dpp_min_event_for_pc.size() + 1));
        services.fragment_dpp_min_row_shr_dsts.insert(in.dst.value);
        services.service_pcs.insert(in.pc);
    }
    if (recognize.compute_dpp_row_shr(in)) {
        services.has_compute_dpp_row_maximum |= is_inplace_vmax_u32_dpp_row_shr(in);
        services.has_compute_dpp_row_or |=
            is_inplace_vor_b32_dpp_row_shr(in) || is_vor_b32_dpp_row_shr_bounded(in);
        services.compute_dpp_row_shr_pcs.insert(in.pc);
        services.compute_dpp_row_shr_event_for_pc.emplace(in.pc, next_compute_dpp_event++);
        services.compute_dpp_row_shr_dsts.insert(in.dst.value);
        services.service_pcs.insert(in.pc);
    }
    if (recognize.compute_dpp_row_ror8(in)) {
        services.has_compute_dpp_row_fadd |= dpp_row_ror8_op(in) == DppRowRor8Op::AddF32;
        services.compute_dpp_row_ror8_pcs.insert(in.pc);
        services.compute_dpp_ror8_event_for_pc.emplace(in.pc, next_compute_dpp_event++);
        services.compute_dpp_row_ror8_dsts.insert(in.dst.value);
        services.service_pcs.insert(in.pc);
    }
    if (recognize.compute_dpp_add_row_mask(in)) {
        services.compute_dpp_add_row_mask_pcs.insert(in.pc);
        services.service_pcs.insert(in.pc);
    }
}

// VCC at ins[i] is what a compare a few instructions back left there, on every way. A compare clears
// the bit of each lane outside EXEC, so lanes nobody launched have none in it either.
bool ServiceDiscovery::compare_result_reaches(size_t i) const {
    for (size_t at = i; at-- > 0;) {
        const auto& earlier = ins[at];
        if (earlier.fmt == Rdna2Format::SOPP && sopp_is_branch(earlier)) return false;
        if (earlier.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(earlier.opcode) &&
            earlier.dst.value == 106)
            return std::ranges::none_of(ins, [&](const Rdna2Inst& jump) {   // from further down
                return jump.fmt == Rdna2Format::SOPP && sopp_is_branch(jump) &&
                       branch_target(jump) > earlier.pc && branch_target(jump) <= ins[i].pc;
            });
        bool writes_vcc = false;
        for_each_scalar_write(earlier, [&](int base, uint32_t width) {
            writes_vcc |= base <= 107 && base + static_cast<int>(width) > 106;
        });
        if (writes_vcc) return false;
    }
    return false;
}

// Did a compare write the lane mask in this scalar pair on every way to ins[i]?
bool ServiceDiscovery::compares_reach(size_t i, int pair) const {
    std::vector<bool> seen(ins.size());
    std::vector<size_t> before;   // what runs just before a place still to be judged
    const auto look_behind = [&](size_t at) {
        const auto visit = [&](size_t from) {
            if (!seen[from]) before.push_back(from);
            seen[from] = true;
        };
        const bool falls_in = at > 0 && !ins[at - 1].is_end &&
                              (ins[at - 1].fmt != Rdna2Format::SOPP || ins[at - 1].opcode != 0x02);
        if (falls_in) visit(at - 1);
        for (size_t from = 0; from < ins.size(); ++from)
            if (ins[from].fmt == Rdna2Format::SOPP && sopp_is_branch(ins[from]) &&
                branch_target(ins[from]) == ins[at].pc)
                visit(from);
        return at > 0;   // else the pair is what the launch left there
    };
    if (!look_behind(i)) return false;
    while (!before.empty()) {
        const size_t at = before.back();
        before.pop_back();
        const Rdna2Inst& in = ins[at];
        const bool compares =
            in.fmt == Rdna2Format::VOPC || (in.fmt == Rdna2Format::VOP3 && in.opcode < 0x100);
        if (compares && !vopc_is_cmpx(in.opcode) && in.dst.value == pair) continue;
        bool overlaps = false;
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            overlaps |= base <= pair + 1 && base + static_cast<int>(width) > pair;
        });
        if (overlaps || !look_behind(at)) return false;
    }
    return true;
}

void ServiceDiscovery::portable_masks(size_t i) {
    const auto& in = ins[i];
    if (packet_raw_masks.contains(in.pc)) services.service_pcs.insert(in.pc);
    const bool vcc_half_move =
        recognize.portable_vcc_half_move_candidate(in) && compare_result_reaches(i);
    services.vcc_half_moves |= vcc_half_move;
    if (vcc_half_move || recognize.portable_mask_ffbh_candidate(in)) {
        services.portable_mask_ffbh_event_for_pc.emplace(
            in.pc, static_cast<uint32_t>(services.portable_mask_ffbh_event_for_pc.size() + 1));
        services.portable_mask_ffbh_dsts.insert(in.dst.value);
        services.service_pcs.insert(in.pc);
    }
    if (recognize.portable_mask_shift_candidate(in) && compares_reach(i, in.src[1].value)) {
        services.portable_mask_shift_pcs.insert(in.pc);
        services.portable_mask_shift_dsts.insert(in.dst.value);
        services.service_pcs.insert(in.pc);
    }
    if (recognize.portable_mask_reduction_candidate(in)) {
        services.portable_mask_reduction_event_for_pc.emplace(
            in.pc, static_cast<uint32_t>(services.portable_mask_reduction_event_for_pc.size() + 1));
        services.portable_mask_reduction_dsts.insert(in.dst.value);
        services.service_pcs.insert(in.pc);
    }
    if (recognize.packet_wqm_candidate(in) || recognize.portable_wqm_candidate(in)) {
        services.packet_wqm_event_for_pc.emplace(
            in.pc, static_cast<uint32_t>(services.packet_wqm_event_for_pc.size() + 1));
        services.packet_wqm_dsts.insert(in.dst.value);
        services.service_pcs.insert(in.pc);
    }
}

bool ServiceDiscovery::readlanes(size_t i) {
    const auto& in = ins[i];
    if (owned_or_portable_readfirstlane_enabled(b) && in.fmt == Rdna2Format::VOP1 &&
        in.opcode == 0x02) {
        if (!owned_or_portable_readfirstlane_candidate(b, in))
            return reject_cfg(b, in.pc, "portable-readfirstlane-form");
        services.portable_readfirstlane_event_for_pc.emplace(
            in.pc, static_cast<uint32_t>(services.portable_readfirstlane_event_for_pc.size() + 1));
        services.portable_readfirstlane_dsts.insert(in.dst.value);
        services.service_pcs.insert(in.pc);
    }
    if (b.has_workgroup_execution() && !b.native_subgroup_size && in.fmt == Rdna2Format::VOP3 &&
        in.opcode == 0x360 && !writelane_spill_arrays.contains(in.src[0].value)) {
        services.portable_readlane_event_for_pc.emplace(
            in.pc, static_cast<uint32_t>(services.portable_readlane_event_for_pc.size() + 1));
        services.portable_readlane_dsts.insert(in.dst.value);
        services.service_pcs.insert(in.pc);
    }
    return true;
}

bool ServiceDiscovery::synchronized_lds(size_t i) {
    const auto& in = ins[i];
    if (request.synchronize_lds_fminmax && b.atomicized_lds_store_pcs.contains(in.pc)) {
        if (!b.is_compute || in.fmt != Rdna2Format::DS || in.ds_gds || b.local_count > b.wave_size)
            return reject_cfg(b, in.pc, "lds-store-common-phase-contract");
        services.synchronized_lds_store_pcs.insert(in.pc);
        services.service_pcs.insert(in.pc);
    }
    if (request.synchronize_lds_fminmax && in.fmt == Rdna2Format::DS &&
        (in.opcode == kDsOpcodeMinF32 || in.opcode == kDsOpcodeMaxF32)) {
        if (!b.is_compute || in.ds_gds || b.local_count > b.wave_size ||
            (in.words[1] & 0xffff0000u) != 0u || b.compute_pgm_rsrc1 == UINT32_MAX)
            return reject_cfg(b, in.pc, "lds-fminmax-common-phase-contract");
        services.lds_fminmax_pcs.insert(in.pc);
        services.service_pcs.insert(in.pc);
    }
    return true;
}

// The lanes of a guest wave run in lockstep, so a compiler needs no s_barrier between a shared write
// and another lane's read of it when the workgroup is one wave. Narrower host subgroups do not: a
// case boundary, which every lane passes through a workgroup barrier, puts the order back. Two
// writes of one word by different lanes keep no order here.
void ServiceDiscovery::lds_lockstep(size_t i) {
    const auto& in = ins[i];
    if (b.native_subgroup_size || !b.is_compute || !b.has_workgroup_execution() ||
        b.ngg_private_lds || in.fmt != Rdna2Format::DS || in.ds_gds)
        return;
    const bool reads = ds_opcode_is_lds_read(in.opcode), writes = ds_opcode_is_lds_write(in.opcode);
    if ((reads && lds_written) || (writes && lds_read)) {
        services.lockstep_pcs.insert(in.pc);
        lds_written = lds_read = false;
    }
    lds_written |= writes;
    lds_read |= reads;
}

bool ServiceDiscovery::compares_and_branches(size_t i) {
    const auto& in = ins[i];
    if (recognize.mask_zero_compare_candidate_source(in) >= 0 ||
        recognize.exec_saved_mask_compare_source(in) >= 0 ||
        recognize.saved_mask_pair_compare_sources(in)[0] >= 0 ||
        recognize.vopc_mask_zero_compare_source(in) >= 0 || recognize.vopc_compares_two_masks(in) ||
        services.b64_mask_scc_vote_pcs.contains(in.pc))
        services.service_pcs.insert(in.pc);
    const bool branch = !recognize.linearized_branch(in) && in.fmt == Rdna2Format::SOPP &&
                        in.opcode >= 0x02 && in.opcode <= 0x09 && in.opcode != 0x03;
    if (branch && branch_target(in) < ins.front().pc)
        return reject_cfg(b, in.pc, "branch-before-region");
    return true;
}

bool ServiceDiscovery::run() {
    for (const auto& in : ins) {
        if (in.is_end) break;
        if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361)
            writelane_spill_arrays.insert(in.dst.value);
    }
    for (size_t i = 0; i < ins.size(); ++i) {
        if (ins[i].is_end) break;
        if (shape.has_guest_barrier && is_guest_barrier(ins[i]))
            services.service_pcs.insert(ins[i].pc);
        if (!lane_shuffles(i)) return false;
        dpp_rows(i);
        portable_masks(i);
        if (!readlanes(i) || !synchronized_lds(i)) return false;
        lds_lockstep(i);
        if (!compares_and_branches(i)) return false;
    }
    return true;
}

}   // namespace

bool plan_services(const SpirvCompute& b, const DispatchRequest& request,
                   const DispatchShape& shape, const ServiceRecognizers& recognize,
                   const ComputeDppQuadOrService& quad_or, const PacketRawMasks& packet_raw_masks,
                   ServicePlan& services) {
    const auto& ins = request.ins;
    find_native_b32_scc_votes(b, ins, shape, recognize, services);
    find_b64_scc_votes(ins, shape, recognize, packet_raw_masks, services);
    // A cross-lane operation ends its block, so the common synchronized phase can publish its result
    // before any invocation advances to the following guest instruction.
    for (const auto& in : ins)
        if (quad_or.contains(in.pc)) services.service_pcs.insert(in.pc);
    if (!ServiceDiscovery(b, request, shape, recognize, packet_raw_masks, services).run())
        return false;
    services.has_portable_compute_dpp_row_shr =
        !b.native_subgroup_size && !services.compute_dpp_row_shr_pcs.empty();
    services.has_portable_compute_dpp_ror8 =
        !b.native_subgroup_size && !services.compute_dpp_row_ror8_pcs.empty();
    services.has_portable_compute_dpp = services.has_portable_compute_dpp_row_shr ||
                                        services.has_portable_compute_dpp_ror8 || quad_or.present();
    services.has_portable_compute_bpermute =
        !b.native_subgroup_size && !services.bpermute_event_for_pc.empty();
    return true;
}

}   // namespace prosper::gpu::dispatcher
