// submit_stages.cpp -- see submit_stages.hpp.
#include "diagnostics/perf/submit_stages.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>

namespace prosper::diagnostics::perf {
namespace {
constexpr std::array<const char*, kSubmitStageCount> kNames{
    "commands", "realize-draws", "bind-resources", "record-draws", "dispatches", "gpu-wait"};

struct Totals {
    std::array<std::atomic<uint64_t>, kSubmitStageCount> ns{};
    std::array<std::atomic<uint64_t>, kSubmitStageCount> entered{};
};
Totals& totals() {
    static Totals* const kept = new Totals;   // read by an exit report, so never destroyed
    return *kept;
}

constexpr int kOutside = -1;
struct Now {
    int stage = kOutside;
    uint64_t since = 0;
};
thread_local Now t_now;

struct Waits {
    std::atomic<const char*> reason{nullptr};
    std::atomic<uint64_t> ns{0}, waits{0};
};
constexpr size_t kWaitReasons = 24;   // the last one takes what no longer fits
std::array<Waits, kWaitReasons>& waits() {
    static auto* const kept = new std::array<Waits, kWaitReasons>;
    return *kept;
}
thread_local const char* t_waits_for = nullptr;

void count_wait(uint64_t ns) {
    const char* const reason = t_waits_for ? t_waits_for : "unexplained";
    for (size_t i = 0; i < kWaitReasons; ++i) {
        Waits& row = waits()[i];
        const char* named = row.reason.load(std::memory_order_acquire);
        if (!named && row.reason.compare_exchange_strong(named, reason)) named = reason;
        if (std::strcmp(named, reason) != 0 && i + 1 < kWaitReasons) continue;
        row.ns.fetch_add(ns, std::memory_order_relaxed);
        row.waits.fetch_add(1, std::memory_order_relaxed);
        return;
    }
}

void switch_to(int stage) {
    const uint64_t now = now_ns();
    if (t_now.stage == static_cast<int>(SubmitStage::GpuWait)) count_wait(now - t_now.since);
    if (t_now.stage != kOutside)
        totals().ns[static_cast<size_t>(t_now.stage)].fetch_add(now - t_now.since,
                                                                std::memory_order_relaxed);
    t_now = {stage, now};
}
}   // namespace

SubmitStageScope::SubmitStageScope(SubmitStage stage, bool opens) {
    if (!enabled() || (!opens && t_now.stage == kOutside)) return;
    counts_ = true;
    outer_ = t_now.stage;
    totals().entered[static_cast<size_t>(stage)].fetch_add(1, std::memory_order_relaxed);
    if (outer_ != static_cast<int>(stage)) switch_to(static_cast<int>(stage));
}
SubmitStageScope::SubmitStageScope(SubmitStage stage) : SubmitStageScope(stage, true) {}
SubmitStageScope SubmitStageScope::within(SubmitStage stage) {
    return {stage, false};
}
SubmitStageScope::~SubmitStageScope() {
    if (counts_ && outer_ != t_now.stage) switch_to(outer_);
}

GpuWaitReason::GpuWaitReason(const char* reason) : outermost_(!t_waits_for) {
    if (outermost_) t_waits_for = reason;
}
GpuWaitReason::~GpuWaitReason() {
    if (outermost_) t_waits_for = nullptr;
}

std::vector<GpuWaitTotal> gpu_wait_totals() {
    std::vector<GpuWaitTotal> read;
    for (const Waits& row : waits())
        if (const char* reason = row.reason.load(std::memory_order_acquire))
            read.push_back({reason, row.ns.load(std::memory_order_relaxed),
                            row.waits.load(std::memory_order_relaxed)});
    std::ranges::stable_sort(read, std::greater{}, &GpuWaitTotal::ns);
    return read;
}

std::string format_gpu_waits(const std::vector<GpuWaitTotal>& read, uint64_t flips) {
    std::string line;
    if (!flips) return line;
    std::array<char, 160> text{};
    for (const GpuWaitTotal& wait : read) {
        std::snprintf(text.data(), text.size(), "%s%s %.2fms (%.1f)", line.empty() ? "" : ", ",
                      wait.reason.c_str(),
                      static_cast<double>(wait.ns) / 1e6 / static_cast<double>(flips),
                      static_cast<double>(wait.waits) / static_cast<double>(flips));
        line += text.data();
    }
    return line.empty() ? line : "per flip, waiting for the GPU: " + line;
}

SubmitStageTotals submit_stage_totals() {
    SubmitStageTotals read;
    for (size_t i = 0; i < kSubmitStageCount; ++i) {
        read.ns[i] = totals().ns[i].load(std::memory_order_relaxed);
        read.entered[i] = totals().entered[i].load(std::memory_order_relaxed);
    }
    return read;
}

std::string format_submit_stages(const SubmitStageTotals& read, uint64_t flips, double seconds) {
    const uint64_t all = std::accumulate(read.ns.begin(), read.ns.end(), uint64_t{0});
    if (!flips || !(seconds > 0) || !all) return {};
    const auto per_flip = [&](uint64_t ns) {
        return static_cast<double>(ns) / 1e6 / static_cast<double>(flips);
    };
    std::array<char, 160> text{};
    std::snprintf(text.data(), text.size(),
                  "executing submits %.2fms of %.2fms per flip: ", per_flip(all),
                  seconds * 1000.0 / static_cast<double>(flips));
    std::string line = text.data();
    std::array<size_t, kSubmitStageCount> order{};
    std::iota(order.begin(), order.end(), size_t{0});
    std::ranges::stable_sort(order, [&](size_t a, size_t b) { return read.ns[a] > read.ns[b]; });
    const char* separator = "";
    for (const size_t i : order) {
        if (!read.ns[i]) continue;
        std::snprintf(text.data(), text.size(), "%s%s %.2fms (%.1f)", separator, kNames[i],
                      per_flip(read.ns[i]),
                      static_cast<double>(read.entered[i]) / static_cast<double>(flips));
        line += text.data();
        separator = ", ";
    }
    return line;
}

}   // namespace prosper::diagnostics::perf
