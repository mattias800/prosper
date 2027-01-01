#include "hle/sync/guest_wait_report.hpp"

#include "diagnostics/env_cache.hpp"
#include "diagnostics/exit_reports.hpp"
#include "host/image/exec_image.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <compare>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace prosper {
namespace {

using Clock = std::chrono::steady_clock;

struct Place {
    uint64_t thread = 0;
    std::array<uint64_t, 4> frames{};
    auto operator<=>(const Place&) const = default;
};

struct Slept {
    double ms = 0, longest = 0;
    uint64_t times = 0;
    std::map<Place, double> woken_by;   // ms
};

struct State {
    std::mutex mutex;
    std::unordered_map<const pthread_cond_t*, Place> last_wake;
    std::map<Place, Slept> waits;
};
State& state() {
    static auto* const s = new State;   // read by the exit report
    return *s;
}

Place here(uint64_t rbp) {
    Place place;
    // Small numbers in the order of first appearance read better than host thread ids.
    static std::atomic<uint64_t> next{1};
    static thread_local const uint64_t number = next.fetch_add(1);
    place.thread = number;
    guest_frames_from_rbp(rbp, place.frames.data(), static_cast<int>(place.frames.size()));
    return place;
}

std::string text(const Place& place) {
    std::string out = "thread " + std::to_string(place.thread);
    for (const uint64_t frame : place.frames)
        if (frame) out += " < " + describe_code_address(frame);
    return out;
}

void report() {
    State& s = state();
    const std::lock_guard<std::mutex> lock(s.mutex);
    std::vector<const std::pair<const Place, Slept>*> rows;
    rows.reserve(s.waits.size());
    for (const auto& row : s.waits) rows.push_back(&row);
    std::ranges::sort(rows, std::greater{}, [](const auto* row) { return row->second.ms; });
    for (size_t i = 0; i < rows.size() && i < 90; ++i) {
        const auto& [place, slept] = *rows[i];
        std::fprintf(stderr, "[guest-waits] %.1f s in %llu sleeps, longest %.1f ms: %s\n",
                     slept.ms / 1000.0, static_cast<unsigned long long>(slept.times), slept.longest,
                     text(place).c_str());
        std::vector<std::pair<double, const Place*>> wakers;
        wakers.reserve(slept.woken_by.size());
        for (const auto& [waker, ms] : slept.woken_by) wakers.emplace_back(ms, &waker);
        std::ranges::sort(wakers, std::greater{}, [](const auto& waker) { return waker.first; });
        for (size_t w = 0; w < wakers.size() && w < 3; ++w)
            std::fprintf(stderr, "[guest-waits]     %.1f s ended by %s\n", wakers[w].first / 1000.0,
                         text(*wakers[w].second).c_str());
    }
}

}   // namespace

bool guest_wait_report_on() {
    static const bool on = [] {
        if (!PROSPER_ENV_ON("PROSPER_GUEST_WAITS")) return false;
        state();
        diagnostics::register_exit_report(report);
        return true;
    }();
    return on;
}

void note_guest_wake(const pthread_cond_t* cond, uint64_t rbp) {
    if (!guest_wait_report_on()) return;
    const Place place = here(rbp);
    State& s = state();
    const std::lock_guard<std::mutex> lock(s.mutex);
    s.last_wake[cond] = place;
}

GuestWaitNote::GuestWaitNote(const pthread_cond_t* cond, uint64_t rbp) {
    if (!guest_wait_report_on()) return;
    cond_ = cond;
    rbp_ = rbp;
    start_ = Clock::now();
}

GuestWaitNote::~GuestWaitNote() {
    if (!cond_) return;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
    const Place place = here(rbp_);
    State& s = state();
    const std::lock_guard<std::mutex> lock(s.mutex);
    Slept& slept = s.waits[place];
    slept.ms += ms;
    slept.longest = std::max(slept.longest, ms);
    ++slept.times;
    if (const auto wake = s.last_wake.find(cond_); wake != s.last_wake.end())
        slept.woken_by[wake->second] += ms;
}

}   // namespace prosper
