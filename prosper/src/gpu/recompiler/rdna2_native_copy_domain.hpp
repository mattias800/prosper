#pragma once

// rdna2_native_copy_domain.hpp -- in which execution domains, and for which S_MOV_B64 forms, a whole
// lane mask may be copied as one predicate. For rdna2_native_logical_words.cpp and its demand analysis.

#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_native_entry_exec_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_native_launch.hpp"
#include "gpu/recompiler/rdna2_parked_mask_reloads.hpp"
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include <bitset>
#include <deque>
#include <map>
#include <optional>

namespace prosper::gpu {

inline std::set<int> copy_entry_masks(const RegState* initial) {
    std::set<int> roots{126, 127};
    if (!initial) return roots;
    if (initial->vcc) {
        roots.insert(106);
        roots.insert(107);
    }
    for (const auto& [root, value] : initial->sreg_bool)
        if (value && root >= 0 && root < 128) roots.insert(root);
    return roots;
}

inline bool native_vcc_copy(const SpirvCompute& b, const Rdna2Inst& in) {
    return b.is_compute && !b.is_fragment_packet() && !b.ngg_workgroup_shell && !b.ngg_one_lane &&
           b.wave_size == 64 && b.native_subgroup_size == 64 && in.fmt == Rdna2Format::SOP1 &&
           in.opcode == kSop1OpcodeMovB64 && in.dst.kind == OperandKind::SGPR &&
           in.dst.value == 106 && in.src[0].kind == OperandKind::SGPR && in.src[0].value >= 0 &&
           in.src[0].value <= 104;
}

// CONFIDENCE: HIGH -- this fragment route preserves the same current B64 predicate.
// Its instruction-order MUST source and generation deadness do not authorize any physical
// words or a ballot after lanes left. Packet/portable and unrelated execution domains differ.
inline bool fragment_copy_domain(const SpirvCompute& b) {
    return b.is_fragment && !b.is_compute && !b.is_vertex && !b.ngg_workgroup_shell &&
           !b.ngg_one_lane && b.guest_stage == GuestShaderStage::Fragment &&
           b.physical_domain == PhysicalExecutionDomain::Invocation && b.wave_size == 64 &&
           !b.allow_b32_masks;
}

// CONFIDENCE: HIGH -- the native NGG shell already carries per-lane predicates. Preserving one
// current whole-mask generation is independent of physical producer participation.
// This grants no packed words, launch coverage or late ballot to the graphics shell.
inline bool ngg_copy_domain(const SpirvCompute& b) {
    return b.ngg_workgroup_shell && !b.ngg_one_lane && b.is_compute && !b.is_fragment &&
           !b.is_vertex && b.guest_stage == GuestShaderStage::Compute &&
           b.physical_domain == PhysicalExecutionDomain::Workgroup && b.wave_size == 64 &&
           b.native_subgroup_size == 64 && !b.allow_b32_masks;
}

inline bool closed_copy_domain(const SpirvCompute& b) {
    return fragment_copy_domain(b) || ngg_copy_domain(b);
}

inline bool ngg_vcc_copy(const SpirvCompute& b, const Rdna2Inst& in) {
    return ngg_copy_domain(b) && in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64 &&
           in.dst.kind == OperandKind::SGPR && in.dst.value == 106 &&
           in.src[0].kind == OperandKind::SGPR && in.src[0].value >= 0 && in.src[0].value <= 104;
}

inline bool fragment_vcc_copy(const SpirvCompute& b, const Rdna2Inst& in) {
    return fragment_copy_domain(b) && in.fmt == Rdna2Format::SOP1 &&
           in.opcode == kSop1OpcodeMovB64 && in.dst.kind == OperandKind::SGPR &&
           in.dst.value == 106 && in.src[0].kind == OperandKind::SGPR && in.src[0].value >= 0 &&
           in.src[0].value <= 104;
}

inline std::array<uint32_t, 10> copy_entry_domain(const SpirvCompute& b) {
    return {static_cast<uint32_t>(b.guest_stage),
            static_cast<uint32_t>(b.physical_domain),
            b.wave_size,
            b.native_subgroup_size,
            b.is_compute,
            b.is_fragment,
            b.is_vertex,
            b.ngg_workgroup_shell,
            b.ngg_one_lane,
            b.allow_b32_masks};
}

}   // namespace prosper::gpu
