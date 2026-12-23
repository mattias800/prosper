#include "diagnostics/perf/readfirst_own_lane.hpp"

#include "diagnostics/exit_reports.hpp"
#include "diagnostics/perf/perf_alarm_rules.hpp"
#include "diagnostics/perf/perf_ledger.hpp"

#include <cinttypes>
#include <cstdio>
#include <mutex>
#include <utility>

namespace prosper::diagnostics::perf {
namespace {
constexpr size_t kAnnouncedPrograms = 64;

struct Inventory {
    std::mutex mutex;
    OwnLaneReadInventory programs;
};
Inventory& inventory() {
    // The exit callback can run after unrelated static destruction; this observer lives to exit.
    static auto* const value = [] {
        auto* state = new Inventory;
        register_exit_report([state] {
            OwnLaneReadInventory snapshot;
            {
                const std::scoped_lock lock(state->mutex);
                snapshot = state->programs;
            }
            const auto text = format_own_lane_readfirst_summary(snapshot, kAnnouncedPrograms);
            if (!text.empty()) std::fputs(text.c_str(), stderr);
        });
        return state;
    }();
    return *value;
}

std::string describe(uint64_t address, const OwnLaneReadProgram& program) {
    char text[96];
    std::snprintf(text, sizeof text,
                  "%s=0x%" PRIx64 " stage=", address ? "program" : "unidentified-program", address);
    return text + program.stage + " wave=" + std::to_string(program.wave_size) +
           " reads=" + std::to_string(program.reads) + " first=" + program.sites;
}
}   // namespace

void note_own_lane_readfirst(uint64_t address, const OwnLaneReadProgram& program) {
    if (!enabled()) return;
    add(Counter::OwnLaneReadfirstPrograms);
    add(Counter::OwnLaneReadfirstSites, program.reads);
    bool first = false;
    size_t programs = 0;
    {
        auto& state = inventory();
        const std::scoped_lock lock(state.mutex);
        const auto [row, inserted] = state.programs.try_emplace(address, program);
        if (inserted) row->second.compilations = 0;
        ++row->second.compilations;
        first = inserted;
        programs = state.programs.size();
    }
    if (!first || programs > kAnnouncedPrograms) return;
    std::fprintf(stderr, "[perf-alarm] rule=readfirstlane-own-lane %s%s\n",
                 describe(address, program).c_str(),
                 programs == kAnnouncedPrograms ? " (later programs only in the exit summary)"
                                                : "");
}

std::string format_own_lane_readfirst_summary(const OwnLaneReadInventory& programs, size_t limit) {
    std::string out;
    size_t listed = 0;
    for (const auto& [address, row] : programs) {
        if (listed++ == limit) break;
        out += "[perf-alarm] summary observer=readfirstlane-own-lane " + describe(address, row) +
               " compilations=" + std::to_string(row.compilations) + "\n";
    }
    if (programs.size() > limit)
        out += "[perf-alarm] summary observer=readfirstlane-own-lane programs-not-listed=" +
               std::to_string(programs.size() - limit) + "\n";
    return out;
}

void append_own_lane_readfirst_alarm(std::vector<AlarmFiring>& out, const WindowSample& w) {
    const auto programs = w.count(Counter::OwnLaneReadfirstPrograms);
    if (!programs) return;
    AlarmFiring alarm;
    alarm.rule = "readfirstlane-own-lane";
    alarm.value = static_cast<double>(programs);
    alarm.threshold = 1;
    alarm.unit = "program compilations";
    alarm.detail = "reads=" + std::to_string(w.count(Counter::OwnLaneReadfirstSites)) +
                   " scope=compiler-read-sites";
    alarm.hint = "v_readfirstlane_b32 gives every lane its own value in these programs, because "
                 "the stage has no host subgroup of the guest wave's size, and nothing proves that "
                 "the lanes agree. Lanes that differ then get different scalars: wrong branches, "
                 "descriptors or counts. The first line for each program names registers and pcs; "
                 "shader_inspect --readfirst replays it";
    out.push_back(std::move(alarm));
}
}   // namespace prosper::diagnostics::perf
