// submitted_work.cpp -- waiting for GPU commands that were submitted and not waited for (#3948). Who may
// go on without waiting, and who has to wait when: docs/gpu/DEFERRED_GUEST_RESULTS.md.
#include "diagnostics/env_submit.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "host/memory/gpu_completion.hpp"

#include <atomic>

namespace prosper::gpu {
namespace {
std::atomic<void (*)()> g_deferred_graphics_retirer{nullptr};
std::atomic<void (*)()> g_chained_compute_retirer{nullptr};
}   // namespace

void set_deferred_graphics_retirer(void (*fn)()) {
    g_deferred_graphics_retirer.store(fn, std::memory_order_release);
}
void retire_deferred_graphics() {
    if (auto* fn = g_deferred_graphics_retirer.load(std::memory_order_acquire)) fn();
}
void set_chained_compute_retirer(void (*fn)()) {
    g_chained_compute_retirer.store(fn, std::memory_order_release);
}
void retire_submitted_work() {
    retire_deferred_graphics();
    if (auto* fn = g_chained_compute_retirer.load(std::memory_order_acquire)) fn();
}
bool compute_chaining_enabled() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): sampled per submit, so that a test can set it
    return !PROSPER_ENV_ON_PER_SUBMIT("PROSPER_NO_COMPUTE_CHAINING");
}

bool guest_readable(uint64_t address, uint32_t bytes) {
    host::await_pending_gpu_writes(address, bytes);
    return guest_mapped_readable(address, bytes);
}

}   // namespace prosper::gpu
