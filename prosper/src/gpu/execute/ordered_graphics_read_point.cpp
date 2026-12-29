#include "gpu/execute/ordered_graphics_read_point_internal.hpp"
#include "gpu/execute/gpu_execute.hpp"

#include <atomic>

namespace prosper::gpu {
namespace {
std::atomic<uint64_t> active_executions{0}, execution_version{0};
std::atomic<bool> execution_version_exhausted{false};
}   // namespace

GraphicsExecutionActivity::GraphicsExecutionActivity() {
    // Count first: an entering peer must not leave a temporary sole-participant permission while
    // advancing the permanent version. Even an execution returning successfully expires old points.
    const auto count = active_executions.fetch_add(1, std::memory_order_acq_rel);
    const auto version = execution_version.fetch_add(1, std::memory_order_acq_rel);
    if (count == UINT64_MAX || version == UINT64_MAX)
        execution_version_exhausted.store(true, std::memory_order_release);
}

GraphicsExecutionActivity::~GraphicsExecutionActivity() {
    active_executions.fetch_sub(1, std::memory_order_acq_rel);
}

uint64_t GraphicsExecutionActivity::current_version() {
    const auto before = execution_version.load(std::memory_order_acquire);
    if (!before || execution_version_exhausted.load(std::memory_order_acquire) ||
        active_executions.load(std::memory_order_acquire) != 1)
        return 0;
    return execution_version.load(std::memory_order_acquire) == before ? before : 0;
}

// Historical failures belong to the baseline; only a new failure breaks this submit's epoch.
bool OrderedGraphicsReadPointIssuer::owned_wave_inputs_current(uint64_t submit,
                                                               const std::vector<DrawItem>& pending,
                                                               uint64_t vertex,
                                                               uint64_t fragment) const {
    if (!submit || !dependencies_ok || !pending.empty() || !baseline.known) return false;
    const auto version = execution_.current_version();
    if (!version) return false;
    for (const uint64_t address : {vertex, fragment}) {
        // Complete ordinary registered programs only. A separately allocated continuation or
        // fused body needs its own association contract, not a guessed front-only identity.
        if (!address || prosper_agc_shader_continuation_for_code(address) ||
            prosper_agc_fused_back_header_for_front(address))
            return false;
        const auto original = registered_graphics_read_source(address);
        if (!original.words || original.words->empty()) return false;
    }
    const auto current = graphics_producer_status();
    return current.known && !current.pending && current.failures == baseline.failures &&
           execution_.current_version() == version;
}

}   // namespace prosper::gpu
