// The end-of-run list of refused programs ranked by the draws they cost, on by default.
#include "gpu/diagnostics/lost_draw_programs.hpp"

#include "diagnostics/exit_reports.hpp"
#include "diagnostics/perf/perf_ledger.hpp"
#include "gpu/diagnostics/draw_disposition.hpp"

#include <gtest/gtest.h>

#include <string>

using prosper::gpu::LostDrawTable;
using prosper::gpu::note_lost_draw_program;

namespace {

size_t count_of(const std::string& text, const std::string& what) {
    size_t n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) ++n;
    return n;
}

} // namespace

TEST(LostDrawTable, NothingLostPrintsNothing) {
    EXPECT_EQ(LostDrawTable().report(16), "");
}

TEST(LostDrawTable, RanksByDrawsLostNotByFirstRefusal) {
    LostDrawTable table;
    table.note("es", 0x1000, "recompile");
    for (int i = 0; i < 3; ++i) table.note("ps", 0x2000, "recompile");
    const auto rows = table.ranked();
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0].program, 0x2000U);
    EXPECT_EQ(rows[0].draws, 3U);
    const std::string text = table.report(16);
    EXPECT_NE(text.find("ps=0x2000 reason=recompile draws=3 (75.0%)"), std::string::npos) << text;
    EXPECT_LT(text.find("0x2000"), text.find("0x1000")) << text;
    EXPECT_EQ(text.find("not listed"), std::string::npos) << text;
}

TEST(LostDrawTable, StageAndReasonSeparateRowsForOneAddress) {
    LostDrawTable table;
    table.note("es", 0x1000, "recompile");
    table.note("gs", 0x1000, "recompile");
    table.note("es", 0x1000, "other");
    EXPECT_EQ(table.ranked().size(), 3U);
}

TEST(LostDrawTable, RowsLeftOutAreCounted) {
    LostDrawTable table;
    for (int i = 0; i < 3; ++i) table.note("ps", 0x1000, "recompile");
    table.note("ps", 0x2000, "recompile");
    table.note("ps", 0x3000, "recompile");
    const std::string text = table.report(1);
    EXPECT_NE(text.find("not listed: 2 draws (table-overflow=0)"), std::string::npos) << text;
}

TEST(LostDrawTable, AFullTableStillCountsKnownAndUnknownPrograms) {
    LostDrawTable table;
    for (uint64_t p = 0; p < LostDrawTable::kMaxPrograms; ++p) table.note("ps", p, "recompile");
    table.note("ps", 0xdead, "recompile");
    table.note("ps", 5, "recompile");
    EXPECT_EQ(table.unlisted(), 1U);
    EXPECT_EQ(table.total(), LostDrawTable::kMaxPrograms + 2);
    EXPECT_EQ(table.ranked().front().program, 5U);
    EXPECT_NE(table.report(LostDrawTable::kMaxPrograms).find("table-overflow=1"),
              std::string::npos);
}

// One case for the process-wide path: the exit reports run at most once per process.
TEST(LostDrawPrograms, ADefaultRunNamesTheProgramAndTheRendererLineSaysWhatItLeavesOut) {
    namespace perf = prosper::diagnostics::perf;
    note_lost_draw_program("ps", 0x4242, "recompile");
    perf::drop_draw_at_realization(perf::DropReason::ShaderRecompileFragment);
    {
        const perf::SuppressDrawDropCounting capture;
        note_lost_draw_program("ps", 0x4242, "recompile");
        perf::drop_draw_at_realization(perf::DropReason::ShaderRecompileFragment);
    }
    prosper::gpu::note_lost_dispatch_program(0x5151, "indirect-dependencies");
    prosper::gpu::note_lost_dispatch_program(0x5151, "indirect-dependencies");
    {
        const perf::SuppressDispatchSkipCounting capture;
        prosper::gpu::note_lost_dispatch_program(0x5151, "indirect-dependencies");
    }
    // One healthy draw, so the renderer's own line is printed and reads dropped=0.
    auto& census = prosper::gpu::draw_disposition_census();
    census.note_seen();
    census.note_recorded();
    census.report_pass();

    testing::internal::CaptureStderr();
    prosper::diagnostics::flush_exit_reports();
    census.report_totals();
    const std::string text = testing::internal::GetCapturedStderr();
    EXPECT_NE(text.find("ps=0x4242 reason=recompile draws=1 (100.0%)"), std::string::npos) << text;
    EXPECT_EQ(count_of(text, "were never drawn"), 1U) << text;
    EXPECT_NE(text.find("[lost-dispatches]   cs=0x5151 reason=indirect-dependencies dispatches=2 "
                        "(100.0%)"),
              std::string::npos)
        << text;
    EXPECT_NE(text.find("dropped=0 scope=renderer-passes lost-before-renderer=1"),
              std::string::npos)
        << text;
}
