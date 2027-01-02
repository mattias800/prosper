#include "gpu/recompiler/rdna2_native_launch.hpp"
#include "gpu/recompiler/compute_dispatch_launch.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <cstddef>
#include <cstdint>

namespace prosper::gpu {
bool native_compute_launches_full_waves(const SpirvCompute& b) {
    // CONFIDENCE: HIGH. A required Vulkan subgroup width does not prove guest entry EXEC.
    // Authentic local/control words prove complete groups independently of unknown indirect counts.
    // The native backend additionally requires full subgroups with flattened LocalSize X.
    // Complete local groups (e.g. 65 workers) are not necessarily complete logical waves.
    const auto& launch = b.guest_compute_launch;
    if (!b.is_compute || b.is_fragment || b.is_vertex || b.is_fragment_packet() ||
        b.guest_stage != GuestShaderStage::Compute ||
        b.physical_domain != PhysicalExecutionDomain::Workgroup || b.ngg_workgroup_shell ||
        b.ngg_one_lane || !b.wave_size || b.native_subgroup_size != b.wave_size ||
        launch.wave_size != b.wave_size || launch.local != b.guest_local_size ||
        !compute_launch_has_complete_local_groups(launch))
        return false;
    const uint64_t count = uint64_t{launch.local[0]} * launch.local[1] * launch.local[2];
    return count && count % b.wave_size == 0 && count == b.local_count;
}

bool native_compute_knows_entry_exec(const SpirvCompute& b) {
    if (b.absent_lanes_run) return false;   // the host's lanes are more than the launch's
    if (native_compute_launches_full_waves(b)) return true;
    // CONFIDENCE: HIGH -- the shell runs the program in no other invocation (guard_invocations), so
    // what the host subgroup has is what the guest wave starts with: in a dispatch sized in threads,
    // whose last group has the threads that are left, and in a group that is part of one wave.
    const auto& launch = b.guest_compute_launch;
    constexpr uint64_t kThreadDimensions = 1u << 5;
    const uint64_t count = uint64_t{launch.local[0]} * launch.local[1] * launch.local[2];
    if (!b.is_compute || b.guest_stage != GuestShaderStage::Compute ||
        b.physical_domain != PhysicalExecutionDomain::Workgroup || b.ngg_workgroup_shell ||
        b.ngg_one_lane || !b.wave_size || b.native_subgroup_size != b.wave_size ||
        launch.wave_size != b.wave_size || launch.local != b.guest_local_size || !count ||
        count != b.local_count)
        return false;
    const bool in_threads = launch.exact_thread_extent &&
                            (launch.launch.known & ComputeDispatchLaunchState::kInitiator) &&
                            (launch.launch.initiator & kThreadDimensions) && launch.threads[0] &&
                            launch.threads[1] && launch.threads[2];
    if (count < b.wave_size) return in_threads || compute_launch_has_complete_local_groups(launch);
    return count % b.wave_size == 0 && in_threads;
}

bool native_compute_has_complete_entry(const SpirvCompute& b) {
    return b.wave_size == 64 && native_compute_launches_full_waves(b);
}

bool saved_mask_physical_launch_matches_original(const SpirvCompute& b) {
    if (b.is_fragment != b.saved_mask_original_fragment_entry) return false;
    if (b.is_fragment) return true;
    // Captured before any physical consumer and retained after Bool-copy revocation. A
    // compute-shaped builder relabelled into another entry domain cannot reuse these facts.
    // Every lane of the wave takes part in both, whatever EXEC the launch gives it.
    return !b.native_compute_physical_entry_expired &&
           (native_compute_has_complete_entry(b) || b.absent_lanes_run) &&
           native_vcc_copy_execution_domain_matches(b) &&
           b.guest_compute_launch == b.saved_mask_original_compute_launch;
}

bool native_mask_half_readlane_has_physical_launch(const SpirvCompute& b, const Rdna2Inst& in) {
    // CONFIDENCE: HIGH. Current physical-half identity alone cannot grant a numeric ballot.
    // Keep direct READLANE DATA under the ordinary scalar mask-word original-launch contract,
    // including exact native Wave64 participation and the captured raw producing profile.
    // Entry-prefix participation can expire across ordinary CFG edges without changing the
    // physical launch. Authenticate that launch separately from the existing per-PC half proof;
    // this prerequisite grants no participation at arbitrary divergent ballot sites.
    if (!native_compute_has_complete_entry(b) || b.saved_mask_original_fragment_entry ||
        b.invocation_guard_merge || !native_vcc_copy_execution_domain_matches(b) ||
        b.guest_compute_launch != b.saved_mask_original_compute_launch ||
        in.pc >= b.saved_mask_original_words.size())
        return false;
    auto original = rdna2_decode_one(b.saved_mask_original_words.data() + in.pc,
                                     b.saved_mask_original_words.size() - in.pc);
    original.pc = in.pc;
    return !in.synthetic_terminator && in == original;
}

bool native_uniform_mov_entry_sources(const RegState* initial, const Rdna2Inst& in,
                                      bool scc_written) {
    if (!initial) return false;
    // SCC holds nothing at launch, so only a read ahead of the first write is a read of that.
    if (!scc_written && (!initial->scc || initial->scc_merge_placeholder) &&
        (scalar_reads_scc(in) ||
         (in.fmt == Rdna2Format::SOPP && (in.opcode == 0x04 || in.opcode == 0x05))))
        return false;
    // Memory/descriptor footprints need a separate proof. This route covers original launch
    // scalar ALU/control only; it does not infer all-path DATA from a textual prior writer.
    if (in.fmt == Rdna2Format::SMEM || in.fmt == Rdna2Format::MUBUF ||
        in.fmt == Rdna2Format::MTBUF || in.fmt == Rdna2Format::MIMG)
        return false;
    for (uint32_t k = 0; k < in.n_src; ++k) {
        if (in.src[k].kind != OperandKind::SGPR) continue;
        const auto width = scalar_alu_source_words(in, k);
        if (!width) return false;
        for (uint32_t half = 0; half < width; ++half) {
            const int word = in.src[k].value + static_cast<int>(half);
            uint32_t value = 0;
            if (word < 0 || word > 105 || sreg_word_may_be_fabricated(*initial, word) ||
                initial->sreg_memory_pattern.contains(word) ||
                initial->sreg_entry_m0.contains(word) ||
                !native_logical_data_word(*initial, word, value) || !value ||
                initial->lane_local_scalars.contains(value))
                return false;
        }
    }
    return true;
}

bool native_uniform_exec_mov_has_full_participation(const SpirvCompute& b, const Rdna2Inst& in) {
    if (!saved_mask_physical_launch_matches_original(b) ||
        !b.native_uniform_exec_mov_pcs.contains(in.pc) ||
        in.pc >= b.saved_mask_original_words.size())
        return false;
    auto original = rdna2_decode_one(b.saved_mask_original_words.data() + in.pc,
                                     b.saved_mask_original_words.size() - in.pc);
    original.pc = in.pc;
    return !in.synthetic_terminator && in == original;
}
}   // namespace prosper::gpu
