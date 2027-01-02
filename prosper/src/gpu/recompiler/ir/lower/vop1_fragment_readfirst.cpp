#include "gpu/recompiler/rdna2_decode.hpp"
#include <cstdint>
#include "gpu/recompiler/rdna2_native_fragment_collectives.hpp"
#include "gpu/recompiler/ir/lower/vop1_fragment_readfirst.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_scalar_exec_scopes.hpp"
#include "gpu/recompiler/spirv/fragment_reconvergence.hpp"

namespace prosper::gpu::ir {
constexpr int kM0 = 124;

bool native_fragment_takes_first_lane(const SpirvCompute& b, uint32_t pc) {
    if (!b.is_fragment || b.is_fragment_packet() || !native_fragment_collective_retry_active())
        return false;
    if (b.wave_folds.contains(pc)) return true;
    if (b.linearized_waterfall_reads.contains(pc)) return false;
    if (!b.local_waterfall_reads) {
        b.local_waterfall_reads.emplace();
        std::vector<Rdna2Inst> walked;
        if (b.saved_mask_liveness_instructions.empty())
            rdna2_walk(b.saved_mask_original_words.data(), b.saved_mask_original_words.size(),
                       walked);
        for (const Rdna2Inst& in : walked.empty() ? b.saved_mask_liveness_instructions : walked)
            if (scalar_scope_local_index_waterfall(b, in)) b.local_waterfall_reads->insert(in.pc);
    }
    return !b.local_waterfall_reads->contains(pc);
}

uint32_t native_fragment_readfirst(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                                   uint32_t source) {
    // This service supplies the missing real broadcast; it grants no ordinary input or memory value.
    if (!b.is_fragment || b.is_compute || b.is_vertex || b.is_fragment_packet() || b.ngg_one_lane ||
        b.ngg_workgroup_shell || b.guest_stage != GuestShaderStage::Fragment ||
        b.physical_domain != PhysicalExecutionDomain::Invocation ||
        (b.wave_size != 32 && b.wave_size != 64) || in.fmt != Rdna2Format::VOP1 || in.opcode != 2 ||
        in.src[0].kind != OperandKind::VGPR || in.dst.value < 0 ||
        (in.dst.value > 107 && in.dst.value != kM0) || in.has_modifier || in.has_sdwa ||
        in.has_dpp || in.src_abs[0] || in.src_neg[0] || in.clamp || in.omod)
        return 0;
    if (const auto fold = b.wave_folds.find(in.pc); fold != b.wave_folds.end()) {
        require_native_fragment_collectives();
        return native_fragment_collective_retry_active()
                   ? fragment_wave_fold_value(b, fold->second, source, rs.exec)
                   : 0;
    }
    // The existing closed local-index waterfall already has an exact lane-local lowering.
    // Leave its admitted retry modules unchanged as well as strict successful modules.
    if (scalar_scope_local_index_waterfall(b, in)) return 0;
    if (b.linearized_waterfall_reads.contains(in.pc)) return 0;
    if (!native_fragment_collective_retry_active()) {
        // This lane's own value is hardware's where every active lane holds it. Where nothing says
        // so, the module needs the wave.
        if (!b.own_lane_readfirst.contains(in.pc))
            require_native_fragment_collectives();
        else if (arbitrary_placeholder_retry_active())
            request_native_fragment_collective_retry();
        return 0;
    }
    return fragment_readfirst_value(b, source, rs.exec);
}
} // namespace prosper::gpu::ir
