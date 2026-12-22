#include "diagnostics/perf/missing_register_read.hpp"

#include "diagnostics/exit_reports.hpp"
#include "diagnostics/perf/perf_alarm_rules.hpp"
#include "diagnostics/perf/perf_ledger.hpp"

#include <cinttypes>
#include <cstdio>
#include <mutex>
#include <numeric>
#include <utility>

namespace prosper::diagnostics::perf {
namespace {
constexpr size_t kAnnouncedPrograms = 64;

struct Inventory {
    std::mutex mutex;
    MissingReadInventory programs;
};
Inventory& inventory() {
    // The exit callback can run after unrelated static destruction; this observer lives to exit.
    static auto* const value = [] {
        auto* state = new Inventory;
        register_exit_report([state] {
            MissingReadInventory snapshot;
            {
                const std::scoped_lock lock(state->mutex);
                snapshot = state->programs;
            }
            const auto text = format_missing_read_summary(snapshot, kAnnouncedPrograms);
            if (!text.empty()) std::fputs(text.c_str(), stderr);
        });
        return state;
    }();
    return *value;
}

std::string program_name(uint64_t address) {
    char text[64];
    std::snprintf(text, sizeof text, "%s=0x%" PRIx64, address ? "program" : "unidentified-program",
                  address);
    return text;
}

Counter cause_counter(size_t cause) {
    return static_cast<Counter>(static_cast<size_t>(Counter::MissingReadsNeverLoaded) + cause);
}
}   // namespace

std::string missing_read_counts(const std::array<uint64_t, kMissingReadCauseNames.size()>& reads) {
    std::string out =
        "reads=" + std::to_string(std::accumulate(reads.begin(), reads.end(), uint64_t{0}));
    for (size_t cause = 0; cause < reads.size(); ++cause)
        out +=
            std::string(" ") + kMissingReadCauseNames[cause] + "=" + std::to_string(reads[cause]);
    return out;
}

void note_missing_register_reads(uint64_t address, const MissingReadProgram& program) {
    if (!enabled()) return;
    add(Counter::MissingReadPrograms);
    for (size_t cause = 0; cause < program.reads.size(); ++cause)
        if (program.reads[cause]) add(cause_counter(cause), program.reads[cause]);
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
    std::fprintf(stderr, "[perf-alarm] rule=missing-register-read %s stage=%s %s first=%s%s\n",
                 program_name(address).c_str(), program.stage.c_str(),
                 missing_read_counts(program.reads).c_str(), program.sites.c_str(),
                 programs == kAnnouncedPrograms ? " (later programs only in the exit summary)"
                                                : "");
}

std::string format_missing_read_summary(const MissingReadInventory& programs, size_t limit) {
    std::string out;
    size_t listed = 0;
    for (const auto& [address, row] : programs) {
        if (listed++ == limit) break;
        out += "[perf-alarm] summary observer=missing-register-read " + program_name(address) +
               " stage=" + row.stage + " compilations=" + std::to_string(row.compilations) + " " +
               missing_read_counts(row.reads) + " first=" + row.sites + "\n";
    }
    if (programs.size() > limit)
        out += "[perf-alarm] summary observer=missing-register-read programs-not-listed=" +
               std::to_string(programs.size() - limit) + "\n";
    return out;
}

void append_missing_read_alarm(std::vector<AlarmFiring>& out, const WindowSample& w) {
    const auto programs = w.count(Counter::MissingReadPrograms);
    if (!programs) return;
    std::array<uint64_t, kMissingReadCauseNames.size()> reads{};
    for (size_t cause = 0; cause < reads.size(); ++cause)
        reads[cause] = w.count(cause_counter(cause));
    AlarmFiring alarm;
    alarm.rule = "missing-register-read";
    alarm.value = static_cast<double>(programs);
    alarm.threshold = 1;
    alarm.unit = "program compilations";
    alarm.detail = missing_read_counts(reads) + " scope=compiler-read-sites";
    alarm.hint = "these programs compute with 0 where the guest reads a register prosper has no "
                 "value for. launch-*: compare the launch registers with the stage shell; "
                 "lost-write: the program did write it, and a join dropped the value. The first "
                 "line for each program names registers and pcs; shader_inspect replays it";
    out.push_back(std::move(alarm));
}
}   // namespace prosper::diagnostics::perf
