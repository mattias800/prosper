#include "gpu/diagnostics/lost_draw_programs.hpp"

#include "diagnostics/exit_reports.hpp"
#include "diagnostics/perf/perf_ledger.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <mutex>
#include <tuple>

namespace prosper::gpu {
namespace {

constexpr size_t kReportedPrograms = 16;

struct Shared {
    std::mutex mutex;
    LostDrawTable table;
};

// Never destroyed: the exit report can run after other statics are gone.
Shared& shared() {
    static Shared* const instance = [] {
        auto* created = new Shared();
        prosper::diagnostics::register_exit_report([created] {
            const std::scoped_lock lock(created->mutex);
            std::fputs(created->table.report(kReportedPrograms).c_str(), stderr);
        });
        return created;
    }();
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
    char line[256];
    std::snprintf(line, sizeof line,
                  "[lost-draws] %" PRIu64 " draws were never drawn because prosper refused their "
                  "shader; %zu program(s), worst first:\n",
                  total_, rows_.size());
    std::string out = line;
    const std::vector<LostDrawProgram> rows = ranked();
    uint64_t listed = 0;
    for (size_t i = 0; i < rows.size() && i < max_rows; ++i) {
        const LostDrawProgram& r = rows[i];
        listed += r.draws;
        std::snprintf(line, sizeof line,
                      "[lost-draws]   %s=0x%" PRIx64 " reason=%.80s draws=%" PRIu64 " (%.1f%%)\n",
                      r.stage.c_str(), r.program, r.reason.c_str(), r.draws,
                      100.0 * static_cast<double>(r.draws) / static_cast<double>(total_));
        out += line;
    }
    if (listed != total_) {
        std::snprintf(line, sizeof line,
                      "[lost-draws]   not listed: %" PRIu64 " draws (table-overflow=%" PRIu64 ")\n",
                      total_ - listed, unlisted_);
        out += line;
    }
    out +=
        "[lost-draws]   next: for es and ps rows, the [refused-shader] line with the same address "
        "has the exact cause and the saved file for `shader_inspect <file>.bin --inputs "
        "<file>.inputs`\n";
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

} // namespace prosper::gpu
