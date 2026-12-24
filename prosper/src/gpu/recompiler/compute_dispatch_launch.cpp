#include "gpu/recompiler/compute_dispatch_launch.hpp"

#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace prosper::gpu {
ComputeDispatchLaunchProfile compute_dispatch_launch_profile(const ComputeShaderConfig& c) {
    return {c.dispatch_launch,
            {c.local_x, c.local_y, c.local_z},
            {c.threads_x, c.threads_y, c.threads_z},
            c.wave_size,
            c.exact_thread_extent};
}

bool compute_dispatch_has_complete_groups(const ComputeShaderConfig& c) {
    return compute_dispatch_has_complete_groups(compute_dispatch_launch_profile(c));
}

bool compute_dispatch_has_complete_groups(const ComputeDispatchLaunchProfile& c) {
    // CONFIDENCE: HIGH. AMD's COMPUTE_DISPATCH_INITIATOR.PARTIAL_TG_EN is independent of
    // USE_THREAD_DIMENSIONS. With partial TG disabled, hardware ignores NUM_THREAD_PARTIAL;
    // normalized dimensions alone cannot establish this control or its producing register words.
    const auto& launch = c.launch;
    constexpr uint64_t shader_enable = 1u, wave32 = 1u << 15u;
    // Ordinary shader-enable, FORCE_START_AT_000, ordered append/order, cache invalidations and
    // wave width. In particular RESTORE is not an original guest entry. Tunnel/reserved/unknown
    // controls and partial/thread-dimension modes are unproved, including every upper 32-bit flag.
    constexpr uint64_t ordinary_controls = 0x8c5du;
    if (launch.known != ComputeDispatchLaunchState::kAll || launch.initiator > UINT32_MAX ||
        !(launch.initiator & shader_enable) || (launch.initiator & ~ordinary_controls) ||
        c.exact_thread_extent || (c.wave_size != 32 && c.wave_size != 64) ||
        c.wave_size != ((launch.initiator & wave32) ? 32u : 64u))
        return false;
    const auto& local = c.local;
    const auto& threads = c.threads;
    for (size_t axis = 0; axis < local.size(); ++axis) {
        const uint32_t full = launch.num_thread[axis] & 0xffffu;
        const uint64_t extent = uint64_t{launch.dimensions[axis]} * full;
        if (!full || !launch.dimensions[axis] || full != local[axis] || extent > UINT32_MAX ||
            extent != threads[axis])
            return false;
    }
    const uint64_t xy = uint64_t{local[0]} * local[1];
    return xy <= std::numeric_limits<uint32_t>::max() / local[2];
}

namespace {
bool complete_indirect_local_groups(const ComputeDispatchLaunchProfile& c) {
    // CONFIDENCE: HIGH. AMD NUM_THREAD_FULL applies independently of group count when
    // PARTIAL_TG_EN is disabled. With USE_THREAD_DIMENSIONS clear, unknown counts can launch no
    // work, but every launched group has this authentic local extent. This grants no global bound.
    // Require the executor's own indirect profile, not a direct profile with a lost field.
    const auto& launch = c.launch;
    constexpr uint32_t local_words =
        ComputeDispatchLaunchState::kInitiator | ComputeDispatchLaunchState::kNumThreadX |
        ComputeDispatchLaunchState::kNumThreadY | ComputeDispatchLaunchState::kNumThreadZ;
    constexpr std::array<uint32_t, 3> absent{};
    // Ordinary controls and the wave width. Partial groups, thread dimensions, tunnel, restore,
    // reserved fields and every upper flag stay excluded.
    constexpr uint64_t ordinary_controls = 0x0c5du, wave32 = 1u << 15u;
    if (launch.known != local_words || launch.dimensions != absent || c.exact_thread_extent ||
        launch.initiator > UINT32_MAX || !(launch.initiator & 1u) ||
        (launch.initiator & ~(ordinary_controls | wave32)) ||
        c.wave_size != ((launch.initiator & wave32) ? 32u : 64u))
        return false;
    // The extent is absent, or whole groups counted by arguments the executor has read.
    const bool counted = c.threads != absent;
    for (size_t axis = 0; axis < c.local.size(); ++axis) {
        const uint32_t full = launch.num_thread[axis] & 0xffffu;
        if (!full || full != c.local[axis]) return false;
        if (counted && (!c.threads[axis] || c.threads[axis] % full != 0)) return false;
    }
    const uint64_t xy = uint64_t{c.local[0]} * c.local[1];
    return xy <= std::numeric_limits<uint32_t>::max() / c.local[2];
}
}   // namespace

bool compute_launch_has_complete_local_groups(const ComputeDispatchLaunchProfile& c) {
    return compute_dispatch_has_complete_groups(c) || complete_indirect_local_groups(c);
}

ComputeDispatchLaunchProfile without_group_counts(ComputeDispatchLaunchProfile c) {
    if (compute_dispatch_has_complete_groups(c)) {
        c.launch.dimensions = {1, 1, 1};
        c.threads = c.local;
    } else if (complete_indirect_local_groups(c)) {
        c.threads = {};   // as if the arguments had not been read
    }
    return c;
}

void forget_group_counts(ComputeShaderConfig& config) {
    const auto launch = without_group_counts(compute_dispatch_launch_profile(config));
    config.dispatch_launch = launch.launch;
    config.threads_x = launch.threads[0];
    config.threads_y = launch.threads[1];
    config.threads_z = launch.threads[2];
}
}   // namespace prosper::gpu
