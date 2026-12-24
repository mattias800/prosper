// lost_draw_programs.hpp -- which refused shader programs lost how many draws, always on.
//
// `dropped-draws` says how many draws were lost and in which stage; the refused-shader index says
// which programs were refused. Neither says which refusal cost the draws, so ranking them needed a
// rerun with PROSPER_DROPPED_DRAW_CENSUS=1. This table is kept on every run and printed once, at
// the end, only when something was lost. It costs a lock and a search of at most 256 rows per LOST
// draw, and nothing per rendered draw.
//
// It covers draws lost because a shader program was refused. Draws lost later, over their resources
// or in the backend, are counted by reason in `dropped-draws` only.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace prosper::gpu {

struct LostDrawProgram {
    std::string stage;   // "es", "ps" or "gs"; "cs" in the table of dispatches
    uint64_t program = 0;   // guest address; run-local, join on it within one log
    std::string reason;
    uint64_t draws = 0;
};

class LostDrawTable {
public:
    static constexpr size_t kMaxPrograms = 256;
    // `unit` names what is counted, "draws" or "dispatches", in the report.
    explicit LostDrawTable(const char* unit = "draws") : unit_(unit) {}
    // Returns the draws lost so far, this one included.
    uint64_t note(const char* stage, uint64_t program, const char* reason);
    // Most expensive first; ties by stage, address, reason, so two equal runs print the same order.
    std::vector<LostDrawProgram> ranked() const;
    uint64_t total() const { return total_; }
    // Draws whose program did not fit in the table. Reported, never folded into another row.
    uint64_t unlisted() const { return unlisted_; }
    // Empty when nothing was lost.
    std::string report(size_t max_rows) const;

private:
    const char* unit_;
    std::vector<LostDrawProgram> rows_;
    uint64_t total_ = 0;
    uint64_t unlisted_ = 0;
};

// The process-wide table. Ignores a re-realization (an F9 or menu capture), like `dropped-draws`.
// `report_during_run` (PROSPER_DROPPED_DRAW_CENSUS=1) also prints the list at powers of two.
void note_lost_draw_program(const char* stage, uint64_t program, const char* reason,
                            bool report_during_run = false);
// A copy of that table, for tests.
LostDrawTable lost_draw_programs();

// The same for dispatches that did not run, whatever the reason: a refused program, resources that do
// not fit it, an indirect dispatch whose producer was lost, a decline of the compute backend.
void note_lost_dispatch_program(uint64_t program, const char* reason);
LostDrawTable lost_dispatch_programs();

}   // namespace prosper::gpu
