// submitted_work.cpp -- waiting for GPU commands that were submitted and not waited for (#3948). Who may
// go on without waiting, and who has to wait when: docs/gpu/DEFERRED_GUEST_RESULTS.md.
#include "diagnostics/env_submit.hpp"
#include "diagnostics/exit_census.hpp"
#include "diagnostics/perf/submit_stages.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/in_place_use.hpp"
#include "host/memory/gpu_completion.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <optional>
#include <vector>

namespace prosper::gpu {
namespace {
std::atomic<void (*)()> g_deferred_graphics_retirer{nullptr};
std::atomic<void (*)()> g_numbered_graphics_leaver{nullptr};
std::atomic<void (*)()> g_chained_compute_retirer{nullptr};

constexpr std::array kRetireReasons{"the end of a submit",
                                    "labels and memory writes",
                                    "copies",
                                    "parser stalls",
                                    "shader inputs read by the CPU",
                                    "writes of the command stream",
                                    "fills on the CPU",
                                    "layers written back"};
static_assert(kRetireReasons.size() == static_cast<size_t>(RetireReason::kCount));

struct RetireCensus {
    struct Row {
        std::atomic<uint64_t> calls{0}, waits{0}, nanoseconds{0};
    };
    std::array<Row, static_cast<size_t>(RetireReason::kCount)> rows;

    void add(RetireReason reason, std::chrono::nanoseconds took) {
        Row& row = rows[static_cast<size_t>(reason)];
        row.calls.fetch_add(1, std::memory_order_relaxed);
        if (took < std::chrono::microseconds{5}) return;   // nothing was pending
        row.waits.fetch_add(1, std::memory_order_relaxed);
        row.nanoseconds.fetch_add(static_cast<uint64_t>(took.count()), std::memory_order_relaxed);
    }
    bool print() const {
        bool any = false;
        for (size_t i = 0; i < rows.size(); ++i) {
            const uint64_t waits = rows[i].waits.load(std::memory_order_relaxed);
            if (!waits) continue;
            any = true;
            std::fprintf(
                stderr, "[submitted-work] waited %.1f s, %llu of %llu times: before %s\n",
                static_cast<double>(rows[i].nanoseconds.load(std::memory_order_relaxed)) / 1e9,
                static_cast<unsigned long long>(waits),
                static_cast<unsigned long long>(rows[i].calls.load(std::memory_order_relaxed)),
                kRetireReasons[i]);
        }
        return any;
    }
};
RetireCensus& retire_census() {
    static RetireCensus* const census = [] {
        auto* made = new RetireCensus;   // read by an exit report, so never destroyed
        diagnostics::register_census(nullptr, [made] { return made->print(); });
        return made;
    }();
    return *census;
}
}   // namespace

void set_deferred_graphics_retirer(void (*fn)()) {
    g_deferred_graphics_retirer.store(fn, std::memory_order_release);
}
void retire_deferred_graphics() {
    if (auto* fn = g_deferred_graphics_retirer.load(std::memory_order_acquire)) fn();
}
void set_numbered_graphics_leaver(void (*fn)()) {
    g_numbered_graphics_leaver.store(fn, std::memory_order_release);
}
void set_chained_compute_retirer(void (*fn)()) {
    g_chained_compute_retirer.store(fn, std::memory_order_release);
}
void retire_submitted_work(RetireReason reason) {
    const auto began = std::chrono::steady_clock::now();
    const diagnostics::perf::GpuWaitReason waits(kRetireReasons[static_cast<size_t>(reason)]);
    retire_deferred_graphics();
    if (auto* fn = g_chained_compute_retirer.load(std::memory_order_acquire)) fn();
    retire_census().add(reason, std::chrono::steady_clock::now() - began);
}
namespace {
// Completion numbers cover all drawing that was submitted.
bool only_numbered_drawing_runs() {
    auto* const leave = g_numbered_graphics_leaver.load(std::memory_order_acquire);
    if (leave) leave();
    return leave != nullptr;
}
}   // namespace
void settle_in_place_use() {
    if (in_place_use().has_open_marks() && only_numbered_drawing_runs())
        in_place_use().settle(host::submitted_gpu_work());
}
void retire_work_that_uses(uint64_t address, uint64_t bytes, RetireReason reason) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): sampled per call, so that a test can set it
    const bool for_all = PROSPER_ENV_ON_PER_SUBMIT("PROSPER_CPU_STORES_WAIT_FOR_ALL");
    const auto runs =
        for_all ? std::vector<host::DirectMemoryRun>{} : direct_memory_behind(address, bytes);
    const auto number =
        !runs.empty() && only_numbered_drawing_runs() ? in_place_use().newest(runs) : std::nullopt;
    if (!number) return retire_submitted_work(reason);
    const auto began = std::chrono::steady_clock::now();
    if (!host::gpu_completion_reached(*number)) {
        const diagnostics::perf::GpuWaitReason waits(kRetireReasons[static_cast<size_t>(reason)]);
        host::wait_for_gpu_completion(*number, host::GpuCompletionReader::Retire);
    }
    retire_census().add(reason, std::chrono::steady_clock::now() - began);
}
namespace {
bool waits_at_submit_end() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): sampled per submit, so that a test can set it
    return PROSPER_ENV_ON_PER_SUBMIT("PROSPER_WAIT_AT_SUBMIT_END");
}
}   // namespace
bool numbered_graphics_may_run_on() {
    return g_numbered_graphics_leaver.load(std::memory_order_acquire) && !waits_at_submit_end();
}
void leave_submitted_work_running(RetireReason reason) {
    if (waits_at_submit_end())
        retire_submitted_work(reason);
    else if (auto* fn = g_numbered_graphics_leaver.load(std::memory_order_acquire))
        fn();
    else
        retire_deferred_graphics();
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
