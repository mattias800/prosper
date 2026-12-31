// gpu-lost names the work that hung, not the call that found the loss.
#include "diagnostics/exit_reports.hpp"
#include "diagnostics/perf/gpu_loss.hpp"
#include "diagnostics/perf/perf_alarm_rules.hpp"
#include "diagnostics/perf/perf_ledger.hpp"
#include "host/platform/gpu_submit_gate.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace prosper::diagnostics::perf;

GpuWork dispatch(uint64_t program, uint64_t index) {
    return {
        .program = program, .submit = 1158, .index = index, .order = 529511, .groups = {47, 1, 1}};
}
// The text between `key=[` and the next `]`.
std::string field(const std::string& line, const std::string& key) {
    const auto at = line.find(key + "=[");
    if (at == std::string::npos) return {};
    const auto from = at + key.size() + 2;
    return line.substr(from, line.find(']', from) - from);
}
std::string lose(const GpuWork& reporter, const char* stage) {
    testing::internal::CaptureStderr();
    note_gpu_loss(reporter, stage);
    return testing::internal::GetCapturedStderr();
}

struct GpuLossAlarm : testing::Test {
    void SetUp() override { reset_gpu_loss_for_test(); }
    void TearDown() override { reset_gpu_loss_for_test(); }
};
}   // namespace

// Little Nightmares 2: the fence of the killed dispatch reports success after 2.1 s, and the next
// dispatch gets the error.
TEST_F(GpuLossAlarm, NamesTheSlowSuccessBeforeTheCallThatFailed) {
    note_gpu_wait(dispatch(0x417e86d00, 23), 0.3, true);
    note_gpu_wait(dispatch(0x417e6ec00, 24), 2091.8, true);
    const auto line = lose(dispatch(0x417e80f00, 25), "queue-submit");
    EXPECT_NE(line.find("[perf-alarm] rule=gpu-lost"), std::string::npos) << line;
    EXPECT_EQ(field(line, "likely-cause"),
              "dispatch program=0x417e6ec00 submit=1158 dispatch=24 order=529511 groups=47x1x1 "
              "took=2092ms fence=success");
    EXPECT_NE(field(line, "reported-by").find("program=0x417e80f00"), std::string::npos) << line;
    EXPECT_NE(line.find("at=queue-submit"), std::string::npos) << line;
}

// The Blood of Dawnwalker: the dispatches run without a wait, so every wait is short and the call that
// found the loss is the only name there was.
TEST_F(GpuLossAlarm, NamesTheFirstDispatchThatNeverEnded) {
    note_gpu_work_started(dispatch(0x1000, 1), 41);
    note_gpu_work_started(dispatch(0x2000, 2), 42);
    note_gpu_work_started(dispatch(0x3000, 3), 43);
    testing::internal::CaptureStderr();
    EXPECT_FALSE(gpu_was_lost());
    note_gpu_loss(dispatch(0x4000, 4), "queue-submit", 41);
    EXPECT_TRUE(gpu_was_lost());
    const auto line = testing::internal::GetCapturedStderr();
    EXPECT_NE(line.find("unfinished-dispatches=2"), std::string::npos) << line;
    EXPECT_NE(field(line, "first-unfinished").find("program=0x2000 "), std::string::npos) << line;
    EXPECT_NE(field(line, "last-dispatch-that-ended").find("program=0x1000 "), std::string::npos)
        << line;
}

TEST_F(GpuLossAlarm, SaysThatEveryDispatchEnded) {
    note_gpu_work_started(dispatch(0x1000, 1), 41);
    testing::internal::CaptureStderr();
    note_gpu_loss(dispatch(0x4000, 4), "graphics-wait", 41);
    const auto line = testing::internal::GetCapturedStderr();
    EXPECT_NE(line.find("unfinished-dispatches=0"), std::string::npos) << line;
}

TEST_F(GpuLossAlarm, NamesTheNewestSuspectAndHowManyWaitsFollowed) {
    note_gpu_wait(dispatch(0x1000, 1), 1500, true);
    note_gpu_wait(dispatch(0x2000, 2), 2000, true);
    note_gpu_wait(dispatch(0x3000, 3), 1, true);
    const auto line = lose(dispatch(0x4000, 4), "queue-submit");
    EXPECT_NE(field(line, "likely-cause").find("program=0x2000"), std::string::npos) << line;
    EXPECT_NE(line.find("waits-after-it=1"), std::string::npos) << line;
}

// The device is already gone when the next wait fails, after no time at all.
TEST_F(GpuLossAlarm, AShortFailedFenceDoesNotHideTheLongWaitBeforeIt) {
    note_gpu_wait(dispatch(0x1000, 1), 2100, true);
    note_gpu_wait(dispatch(0x2000, 2), 0.3, false);
    const auto line = lose(dispatch(0x3000, 3), "queue-submit");
    EXPECT_NE(field(line, "likely-cause").find("program=0x1000"), std::string::npos) << line;
    EXPECT_NE(line.find("] waits-after-it=1 failed-fence="), std::string::npos) << line;
    EXPECT_NE(field(line, "failed-fence").find("program=0x2000"), std::string::npos) << line;
}

TEST_F(GpuLossAlarm, ALongFailedFenceIsNamedOnce) {
    note_gpu_wait(dispatch(0x1000, 1), 1, true);
    note_gpu_wait(dispatch(0x2000, 2), 2100, false);
    const auto line = lose(dispatch(0x3000, 3), "queue-submit");
    EXPECT_NE(field(line, "likely-cause").find("program=0x2000"), std::string::npos) << line;
    EXPECT_EQ(line.find("failed-fence="), std::string::npos) << line;
}

TEST_F(GpuLossAlarm, AShortFailedFenceIsTheCauseWhenNoWaitWasLong) {
    note_gpu_wait(dispatch(0x1000, 1), 30, true);
    note_gpu_wait({.kind = GpuWork::Kind::Draws,
                   .program = 0x500a,
                   .last_program = 0x500b,
                   .submit = 7,
                   .index = 3,
                   .draws = 12},
                  4, false);
    const auto line = lose(dispatch(0x2000, 2), "graphics-wait");
    EXPECT_EQ(field(line, "likely-cause"),
              "draws=12 first-pixel-program=0x500a last-pixel-program=0x500b submit=7 first-draw=3 "
              "took=4ms fence=failed");
}

TEST_F(GpuLossAlarm, SaysUnknownWhenEveryWaitWasShort) {
    note_gpu_wait(dispatch(0x1000, 1), 3000, true);
    for (uint64_t i = 0; i < kGpuWaitHistory; ++i) note_gpu_wait(dispatch(0x2000 + i, i), 1, true);
    const auto line = lose(dispatch(0x9000, 99), "queue-submit");
    EXPECT_NE(line.find("likely-cause=unknown reported-by"), std::string::npos) << line;
    EXPECT_NE(field(line, "last-finished").find("program=0x200f"), std::string::npos) << line;
}

// Little Nightmares II: the 160 s run ended inside the hung dispatch, and the log said nothing.
TEST_F(GpuLossAlarm, ARunThatEndsInTheHangStillNamesIt) {
    EXPECT_EQ(suspected_gpu_loss(), "");
    note_gpu_wait(dispatch(0x1000, 1), 1, true);
    EXPECT_EQ(suspected_gpu_loss(), "");
    testing::internal::CaptureStderr();
    note_gpu_wait(dispatch(0x2000, 2), 2044, true);
    prosper::diagnostics::flush_exit_reports();
    const auto line = testing::internal::GetCapturedStderr();
    EXPECT_NE(line.find("rule=gpu-lost SUSPECTED"), std::string::npos) << line;
    EXPECT_NE(field(line, "likely-cause").find("program=0x2000"), std::string::npos) << line;
}

TEST_F(GpuLossAlarm, ARunThatEndsAtTheFailedFenceNamesTheLongWaitToo) {
    note_gpu_wait(dispatch(0x1000, 1), 2100, true);
    note_gpu_wait(dispatch(0x2000, 2), 0.3, false);
    const std::string suspect = suspected_gpu_loss();
    EXPECT_EQ(suspect.find("[dispatch program=0x1000 "), 0u) << suspect;
    EXPECT_NE(suspect.find("failed-fence=[dispatch program=0x2000 "), std::string::npos) << suspect;
}

TEST_F(GpuLossAlarm, NothingIsSuspectedAfterLaterWorkOrAReportedLoss) {
    note_gpu_wait(dispatch(0x1000, 1), 2044, true);
    note_gpu_wait(dispatch(0x2000, 2), 1, true);   // the device survived
    EXPECT_EQ(suspected_gpu_loss(), "");
    note_gpu_wait(dispatch(0x3000, 3), 2044, true);
    EXPECT_NE(suspected_gpu_loss(), "");
    lose(dispatch(0x4000, 4), "queue-submit");     // that line names it already
    EXPECT_EQ(suspected_gpu_loss(), "");
}

TEST_F(GpuLossAlarm, OnlyTheFirstLossCounts) {
    const auto& counter = ledger().counters[static_cast<size_t>(Counter::GpuDeviceLosses)];
    const auto before = counter.load();
    EXPECT_FALSE(lose(dispatch(0x1000, 1), "queue-submit").empty());
    EXPECT_TRUE(lose(dispatch(0x2000, 2), "queue-submit").empty());
    EXPECT_EQ(counter.load(), before + 1);
}

TEST_F(GpuLossAlarm, WhatTheClosedSubmitGateAnswersIsNoLoss) {
    prosper::gpu_submit_gate_begin_shutdown();
    EXPECT_TRUE(lose(dispatch(0x1000, 1), "queue-submit").empty());
    EXPECT_FALSE(gpu_was_lost());
    prosper::gpu_submit_gate_reset();
    EXPECT_FALSE(lose(dispatch(0x1000, 1), "queue-submit").empty());
}

TEST_F(GpuLossAlarm, TheWindowRuleFiresAtOnceAndIsQuietWithoutALoss) {
    WindowSample window;
    window.seconds = 5;
    const auto fired = [&] {
        return std::ranges::any_of(evaluate_rules(window, {}), [](const AlarmFiring& alarm) {
            return std::string_view(alarm.rule) == "gpu-lost";
        });
    };
    EXPECT_FALSE(fired());
    EXPECT_TRUE(rule_has_data("gpu-lost", window));
    window.counters[static_cast<size_t>(Counter::GpuDeviceLosses)] = 1;
    EXPECT_TRUE(fired());
    EXPECT_EQ(sustain_windows("gpu-lost"), 1u);
}
