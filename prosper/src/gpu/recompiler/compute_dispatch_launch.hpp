#pragma once

#include <array>
#include <cstdint>

namespace prosper::gpu {

// Observed dispatch words, not an all-lanes-active assertion. Each presence bit names one real
// producing word. Legacy/offline callers have no words; an unresolved indirect dispatch has no
// dimensions. Consumers must independently validate the hardware fields and normalized config.
struct ComputeDispatchLaunchState {
    static constexpr uint32_t kInitiator = 1u;
    static constexpr uint32_t kNumThreadX = 2u, kNumThreadY = 4u, kNumThreadZ = 8u;
    static constexpr uint32_t kDimX = 16u, kDimY = 32u, kDimZ = 64u;
    static constexpr uint32_t kAll = 127u;

    uint32_t known = 0;
    uint64_t initiator = 0;
    std::array<uint32_t, 3> num_thread{};
    std::array<uint32_t, 3> dimensions{};

    bool operator==(const ComputeDispatchLaunchState&) const = default;
};

// Compact original producing profile used by entry proofs. Keep every raw observed word and
// normalized dimension in identity; equal geometry alone is not equal dispatch authority.
struct ComputeDispatchLaunchProfile {
    ComputeDispatchLaunchState launch;
    std::array<uint32_t, 3> local{};
    std::array<uint32_t, 3> threads{};
    uint32_t wave_size = 0;
    bool exact_thread_extent = false;

    bool operator==(const ComputeDispatchLaunchProfile&) const = default;
};

struct ComputeShaderConfig;
ComputeDispatchLaunchProfile compute_dispatch_launch_profile(const ComputeShaderConfig&);
// Prove that the observed packet launches complete local groups. This says nothing about a
// complete logical guest wave (a local group can contain 65 workers), subsequent guest EXEC, or
// current host participation. Unknown/partial/thread-dimension launches remain outside this scope.
bool compute_dispatch_has_complete_groups(const ComputeShaderConfig&);
bool compute_dispatch_has_complete_groups(const ComputeDispatchLaunchProfile&);
// Every group the dispatch launches has the whole local extent. Also true for an indirect dispatch,
// whose group counts are no register words; it says nothing about how many groups there are.
bool compute_launch_has_complete_local_groups(const ComputeDispatchLaunchProfile&);
// The launch as the compiler sees it. Where every group is complete, how many there are decides
// nothing a module contains: one group per axis stands for any number, so a dispatch of another size
// finds the module it already has. Every other launch comes back as it is. The resources whose proofs
// do read the counts keep them (compute_resources_need_group_counts).
ComputeDispatchLaunchProfile without_group_counts(ComputeDispatchLaunchProfile);
void forget_group_counts(ComputeShaderConfig&);
} // namespace prosper::gpu
