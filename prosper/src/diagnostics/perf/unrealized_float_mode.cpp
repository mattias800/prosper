#include "diagnostics/perf/unrealized_float_mode.hpp"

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
    UnrealizedFloatInventory programs;
};
Inventory& inventory() {
    // The exit callback can run after unrelated static destruction; this observer lives to exit.
    static auto* const value = [] {
        auto* state = new Inventory;
        register_exit_report([state] {
            UnrealizedFloatInventory snapshot;
            {
                const std::scoped_lock lock(state->mutex);
                snapshot = state->programs;
            }
            const auto text = format_unrealized_float_summary(snapshot, kAnnouncedPrograms);
            if (!text.empty()) std::fputs(text.c_str(), stderr);
        });
        return state;
    }();
    return *value;
}

std::string describe(uint64_t address, const UnrealizedFloatProgram& program) {
    char text[96];
    std::snprintf(text, sizeof text,
                  "%s=0x%" PRIx64 " stage=", address ? "program" : "unidentified-program", address);
    return text + program.stage + " float-mode=" + program.mode + " missing=" + program.missing;
}
}   // namespace

void note_unrealized_float_mode(uint64_t address, const UnrealizedFloatProgram& program) {
    if (!enabled()) return;
    add(Counter::UnrealizedFloatModePrograms);
    if (program.mode == "unknown") add(Counter::UnrealizedFloatModeUnknown);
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
    std::fprintf(stderr, "[perf-alarm] rule=float-mode-unrealized %s%s\n",
                 describe(address, program).c_str(),
                 programs == kAnnouncedPrograms ? " (later programs only in the exit summary)"
                                                : "");
}

std::string format_unrealized_float_summary(const UnrealizedFloatInventory& programs,
                                            size_t limit) {
    std::string out;
    size_t listed = 0;
    for (const auto& [address, row] : programs) {
        if (listed++ == limit) break;
        out += "[perf-alarm] summary observer=float-mode-unrealized " + describe(address, row) +
               " compilations=" + std::to_string(row.compilations) + "\n";
    }
    if (programs.size() > limit)
        out += "[perf-alarm] summary observer=float-mode-unrealized programs-not-listed=" +
               std::to_string(programs.size() - limit) + "\n";
    return out;
}

void append_unrealized_float_alarm(std::vector<AlarmFiring>& out, const WindowSample& w) {
    const auto programs = w.count(Counter::UnrealizedFloatModePrograms);
    if (!programs) return;
    AlarmFiring alarm;
    alarm.rule = "float-mode-unrealized";
    alarm.value = static_cast<double>(programs);
    alarm.threshold = 1;
    alarm.unit = "program compilations";
    alarm.detail = "launch-mode-unknown=" +
                   std::to_string(w.count(Counter::UnrealizedFloatModeUnknown)) +
                   " scope=selected-modules-with-float-arithmetic";
    alarm.hint = "The guest asks for a denormal or rounding mode that the module does not declare, "
                 "so the host uses its own: results can differ in subnormal values and in the last "
                 "bit. The first line for each program names what is missing: a "
                 "VkPhysicalDeviceFloatControlsProperties member this device lacks, a FLOAT_MODE "
                 "field with no SPIR-V execution mode, or a launch mode that never arrived. "
                 "vulkaninfo shows the properties";
    out.push_back(std::move(alarm));
}
}   // namespace prosper::diagnostics::perf
