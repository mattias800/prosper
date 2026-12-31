#include "diagnostics/perf/gpu_loss.hpp"

#include "diagnostics/exit_reports.hpp"
#include "diagnostics/perf/perf_alarm_rules.hpp"
#include "diagnostics/perf/perf_ledger.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <mutex>
#include <ranges>

namespace prosper::diagnostics::perf {
namespace {
std::atomic<bool> submissions_closed{false};
struct State {
    std::mutex mutex;
    std::array<GpuWait, kGpuWaitHistory> ring;
    uint64_t waits = 0;
    struct Started {
        GpuWork work;
        uint64_t number = 0;
    };
    std::array<Started, kGpuStartedHistory> started;
    uint64_t starts = 0;
    std::string report;   // of the first loss
    bool exit_check_registered = false;
};
State& state() {
    static auto* const value = new State;   // the exit report outlives static destruction
    return *value;
}

std::string describe(const GpuWork& work) {
    char text[256];
    if (work.kind == GpuWork::Kind::Dispatch)
        std::snprintf(text, sizeof text,
                      "dispatch program=0x%" PRIx64 " submit=%" PRIu64 " dispatch=%" PRIu64
                      " order=%" PRIu64 " groups=%ux%ux%u",
                      work.program, work.submit, work.index, work.order, work.groups[0],
                      work.groups[1], work.groups[2]);
    else
        std::snprintf(text, sizeof text,
                      "draws=%" PRIu64 " first-pixel-program=0x%" PRIx64
                      " last-pixel-program=0x%" PRIx64 " submit=%" PRIu64 " first-draw=%" PRIu64,
                      work.draws, work.program, work.last_program, work.submit, work.index);
    return text;
}

std::string took(const GpuWait& wait) {
    char text[64];
    std::snprintf(text, sizeof text, " took=%.0fms fence=%s", wait.ms,
                  wait.completed ? "success" : "failed");
    return text;
}

// The wait behind a loss, and the fence that failed when that is another one. Empty: every wait was
// short and succeeded.
std::string suspects(std::span<const GpuWait> history) {
    const auto newest_first = history | std::views::reverse;
    const auto named = [&](const auto& wait) {
        return "[" + describe(wait->work) + took(*wait) + "] waits-after-it=" +
               std::to_string(std::ranges::distance(newest_first.begin(), wait));
    };
    const auto reset_long = std::ranges::find_if(
        newest_first, [](const GpuWait& wait) { return wait.ms >= kGpuResetWaitMs; });
    const auto failed =
        std::ranges::find_if(newest_first, [](const GpuWait& wait) { return !wait.completed; });
    const auto none = newest_first.end();
    // A failed fence proves only that the device was lost by then. A wait that was long enough for
    // a reset is the cause, and it may well have reported success.
    if (reset_long == none) return failed == none ? "" : named(failed);
    if (failed == none || failed == reset_long) return named(reset_long);
    return named(reset_long) + " failed-fence=" + named(failed);
}

std::vector<GpuWait> history_of(const State& s) {
    std::vector<GpuWait> history;
    const uint64_t kept = std::min<uint64_t>(s.waits, kGpuWaitHistory);
    for (uint64_t i = s.waits - kept; i < s.waits; ++i)
        history.push_back(s.ring[i % kGpuWaitHistory]);
    return history;
}

// The dispatches that were started and never ended. Empty when none is known.
std::string unfinished(const State& s, uint64_t last_number) {
    const State::Started* first = nullptr;
    const State::Started* newest_done = nullptr;
    uint64_t count = 0;
    const uint64_t kept = std::min<uint64_t>(s.starts, kGpuStartedHistory);
    for (uint64_t i = s.starts - kept; i < s.starts; ++i) {
        const State::Started& started = s.started[i % kGpuStartedHistory];
        if (started.number <= last_number) {
            newest_done = &started;
            continue;
        }
        if (!first) first = &started;
        ++count;
    }
    if (!first) return s.starts ? " unfinished-dispatches=0" : "";
    std::string out = " unfinished-dispatches=" + std::to_string(count) + " first-unfinished=[" +
                      describe(first->work) + "]";
    if (newest_done) out += " last-dispatch-that-ended=[" + describe(newest_done->work) + "]";
    return out;
}
}   // namespace

std::string format_gpu_loss(std::span<const GpuWait> history, const GpuWork& reporter,
                            const char* stage) {
    const std::string cause = suspects(history);
    std::string out = "likely-cause=" + (cause.empty() ? "unknown" : cause) + " reported-by=[" +
                      describe(reporter) + "] at=" + stage;
    if (cause.empty() && !history.empty())
        out += " last-finished=[" + describe(history.back().work) + took(history.back()) + "]";
    return out;
}

std::string suspected_gpu_loss() {
    State& s = state();
    const std::scoped_lock lock(s.mutex);
    if (!s.report.empty() || s.waits == 0) return {};
    const std::vector<GpuWait> history = history_of(s);
    if (history.back().completed && history.back().ms < kGpuResetWaitMs) return {};
    return suspects(history);
}

void note_gpu_work_started(const GpuWork& work, uint64_t number) {
    if (!enabled()) return;
    State& s = state();
    const std::scoped_lock lock(s.mutex);
    s.started[s.starts++ % kGpuStartedHistory] = {work, number};
}

void note_gpu_wait(const GpuWork& work, double ms, bool completed) {
    if (!enabled()) return;
    State& s = state();
    {
        const std::scoped_lock lock(s.mutex);
        s.ring[s.waits++ % kGpuWaitHistory] = {work, ms, completed};
        if ((completed && ms < kGpuResetWaitMs) || s.exit_check_registered) return;
        s.exit_check_registered = true;
    }
    register_exit_report([] {
        const std::string suspect = suspected_gpu_loss();
        if (suspect.empty()) return;
        std::fprintf(stderr,
                     "[perf-alarm] summary rule=gpu-lost SUSPECTED: the run ended before any GPU "
                     "work completed after a wait as long as a GPU reset. likely-cause=%s\n",
                     suspect.c_str());
    });
}

void note_submissions_closed(bool closed) {
    submissions_closed.store(closed);
}

bool note_gpu_loss(const GpuWork& reporter, const char* stage, uint64_t last_number) {
    if (!enabled() || submissions_closed.load()) return false;
    State& s = state();
    std::string report;
    {
        const std::scoped_lock lock(s.mutex);
        if (!s.report.empty()) return false;
        report = s.report =
            format_gpu_loss(history_of(s), reporter, stage) + unfinished(s, last_number);
    }
    add(Counter::GpuDeviceLosses);
    std::fprintf(
        stderr,
        "[perf-alarm] rule=gpu-lost THE GPU WAS LOST: nothing is drawn or computed after "
        "this. %s hint=the kernel resets a GPU whose work runs for about 2 s, and then "
        "completes that work's fence, so a long wait just before the loss names the work "
        "that hung: usually a loop whose exit depends on data that an earlier skipped or "
        "wrong dispatch should have written (see the [compute] skip lines above). "
        "first-unfinished names the dispatch the GPU was at, unless draws just in front of "
        "it hung. "
        "likely-cause=unknown: re-run with PROSPER_GPU_BREADCRUMBS=1\n",
        report.c_str());
    register_exit_report([report] {
        std::fprintf(stderr, "[perf-alarm] summary rule=gpu-lost %s\n", report.c_str());
    });
    return true;
}

bool gpu_was_lost() {
    State& s = state();
    const std::scoped_lock lock(s.mutex);
    return !s.report.empty();
}

void append_gpu_loss_alarm(std::vector<AlarmFiring>& out, const WindowSample& w) {
    const uint64_t losses = w.count(Counter::GpuDeviceLosses);
    if (!losses) return;
    AlarmFiring alarm;
    alarm.rule = "gpu-lost";
    alarm.value = static_cast<double>(losses);
    alarm.threshold = 1;
    alarm.unit = "device losses";
    alarm.detail = "scope=process";
    alarm.hint = "nothing is drawn or computed after a device loss; the earlier "
                 "`rule=gpu-lost THE GPU WAS LOST` line names the work that hung";
    out.push_back(std::move(alarm));
}

void reset_gpu_loss_for_test() {
    State& s = state();
    const std::scoped_lock lock(s.mutex);
    s.waits = 0;
    s.starts = 0;
    s.report.clear();
    s.exit_check_registered = false;
}
}   // namespace prosper::diagnostics::perf
