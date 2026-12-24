#include "gpu/diagnostics/lost_draw_programs.hpp"

#include "diagnostics/exit_reports.hpp"
#include "diagnostics/perf/perf_ledger.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>

namespace prosper::gpu {
namespace {

constexpr size_t kReportedPrograms = 16;

struct Shared {
    explicit Shared(const char* unit) : table(unit) {}
    std::mutex mutex;
    LostDrawTable table;
};

// Never destroyed: the exit report can run after other statics are gone.
Shared* make_shared_table(const char* unit) {
    auto* created = new Shared(unit);
    prosper::diagnostics::register_exit_report([created] {
        const std::scoped_lock lock(created->mutex);
        std::fputs(created->table.report(kReportedPrograms).c_str(), stderr);
    });
    return created;
}
Shared& shared() {
    static Shared* const instance = make_shared_table("draws");
    return *instance;
}
Shared& shared_dispatches() {
    static Shared* const instance = make_shared_table("dispatches");
    return *instance;
}

} // namespace

uint64_t LostDrawTable::note(const char* stage, uint64_t program, const char* reason) {
    ++total_;
    const auto row = std::ranges::find_if(rows_, [&](const LostDrawProgram& r) {
        return r.program == program && r.stage == stage && r.reason == reason;
    });
    if (row != rows_.end())
        ++row->draws;
    else if (rows_.size() < kMaxPrograms)
        rows_.push_back({stage, program, reason, 1});
    else
        ++unlisted_;
    return total_;
}

std::vector<LostDrawProgram> LostDrawTable::ranked() const {
    std::vector<LostDrawProgram> rows = rows_;
    std::ranges::sort(rows, [](const LostDrawProgram& a, const LostDrawProgram& b) {
        return std::tie(b.draws, a.stage, a.program, a.reason) <
               std::tie(a.draws, b.stage, b.program, b.reason);
    });
    return rows;
}

std::string LostDrawTable::report(size_t max_rows) const {
    if (total_ == 0) return {};
    const bool draws = std::string_view(unit_) == "draws";
    char line[256];
    std::snprintf(line, sizeof line, "[lost-%s] %" PRIu64 " %s; %zu program(s), worst first:\n",
                  unit_, total_,
                  draws ? "draws were never drawn because prosper refused their shader"
                        : "dispatches never ran",
                  rows_.size());
    std::string out = line;
    const std::vector<LostDrawProgram> rows = ranked();
    uint64_t listed = 0;
    for (size_t i = 0; i < rows.size() && i < max_rows; ++i) {
        const LostDrawProgram& r = rows[i];
        listed += r.draws;
        std::snprintf(line, sizeof line,
                      "[lost-%s]   %s=0x%" PRIx64 " reason=%.80s %s=%" PRIu64 " (%.1f%%)\n", unit_,
                      r.stage.c_str(), r.program, r.reason.c_str(), unit_, r.draws,
                      100.0 * static_cast<double>(r.draws) / static_cast<double>(total_));
        out += line;
    }
    if (listed != total_) {
        std::snprintf(line, sizeof line,
                      "[lost-%s]   not listed: %" PRIu64 " %s (table-overflow=%" PRIu64 ")\n",
                      unit_, total_ - listed, unit_, unlisted_);
        out += line;
    }
    out +=
        std::string("[lost-") + unit_ + "]   next: for " +
        (draws ? "es and ps rows" : "a refused program") +
        ", the [refused-shader] line with the same address has the exact cause and the saved file "
        "for `shader_inspect <file>.bin --inputs <file>.inputs`\n";
    return out;
}

void note_lost_draw_program(const char* stage, uint64_t program, const char* reason,
                            bool report_during_run) {
    if (prosper::diagnostics::perf::thread_draw_drop_suppression()) return;
    Shared& s = shared();
    const std::scoped_lock lock(s.mutex);
    const uint64_t n = s.table.note(stage, program, reason);
    if (report_during_run && n >= 256 && (n & (n - 1)) == 0)
        std::fputs(s.table.report(kReportedPrograms).c_str(), stderr);
}

LostDrawTable lost_draw_programs() {
    Shared& s = shared();
    const std::scoped_lock lock(s.mutex);
    return s.table;
}

void note_lost_dispatch_program(uint64_t program, const char* reason) {
    if (prosper::diagnostics::perf::thread_dispatch_skip_suppression()) return;
    Shared& s = shared_dispatches();
    const std::scoped_lock lock(s.mutex);
    s.table.note("cs", program, reason);
}

LostDrawTable lost_dispatch_programs() {
    Shared& s = shared_dispatches();
    const std::scoped_lock lock(s.mutex);
    return s.table;
}

} // namespace prosper::gpu
