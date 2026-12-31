// service_recognizers.hpp -- pure instruction recognition for the CFG dispatcher.
// Candidate discovery is syntactic, so block splitting does not depend on a path-local register
// lifetime. Whether a candidate becomes a service is decided later, from the MUST facts and the
// live RegState of the case that emits it.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <array>
#include <cstdint>
#include <unordered_set>

namespace prosper::gpu {
struct SpirvCompute;
}

namespace prosper::gpu::dispatcher {

struct ServiceRecognizers {
    const SpirvCompute& b;   // stage, wave size and topology only; nothing here emits
    const std::unordered_set<uint32_t>* linearized = nullptr;   // safe branches; graphics only
    bool proven_wave32_masks = false;
    uint32_t initial_active = 0;   // non-zero: a padded launch, some lanes never run

    bool linearized_branch(const Rdna2Inst& in) const;
    bool cfg_terminator(const Rdna2Inst& in) const;

    // The *_source functions return the SGPR of the compared mask, or -1.
    int mask_zero_compare_candidate_source(const Rdna2Inst& in) const;
    bool mask_zero_compare_inverts(const Rdna2Inst& in) const;
    int exec_saved_mask_compare_source(const Rdna2Inst& in) const;
    std::array<int, 2> saved_mask_pair_compare_sources(const Rdna2Inst& in) const;
    bool fragment_dpp_min_row_shr(const Rdna2Inst& in) const;
    bool compute_dpp_row_shr(const Rdna2Inst& in) const;
    bool compute_dpp_row_ror8(const Rdna2Inst& in) const;
    bool compute_dpp_add_row_mask(const Rdna2Inst& in) const;
    int vopc_mask_zero_compare_source(const Rdna2Inst& in) const;
    bool vopc_mask_zero_compare_inverts(const Rdna2Inst& in) const;
    // V_CMP_{EQ,NE}_U64 vcc, mask, mask of a pixel program, where both are masks on every path.
    bool vopc_compares_two_masks(const Rdna2Inst& in) const;
    bool b64_mask_logical_opcode(const Rdna2Inst& in) const;
    bool portable_mask_ffbh_candidate(const Rdna2Inst& in) const;
    bool portable_vcc_half_move_candidate(const Rdna2Inst& in) const;
    bool portable_mask_shift_candidate(const Rdna2Inst& in) const;
    bool portable_mask_reduction_candidate(const Rdna2Inst& in) const;
    bool packet_wqm_candidate(const Rdna2Inst& in) const;
    bool portable_wqm_candidate(const Rdna2Inst& in) const;
    int wave64_mask_reduction_source(const Rdna2Inst& in) const;
    int wave64_mbcnt_mask_root(const Rdna2Inst& in) const;
};

// This lane's bit of a mask that saved_mask_pair_compare_sources names; 0 if the state has none.
uint32_t saved_pair_mask(const RegState& state, int root);

}   // namespace prosper::gpu::dispatcher
