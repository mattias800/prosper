// A program that computes with a fabricated zero fires at once; checked programs without one do not.
#include "diagnostics/perf/missing_register_read.hpp"
#include "diagnostics/perf/perf_alarm_rules.hpp"
#include "diagnostics/perf/perf_alarms.hpp"
#include "diagnostics/perf/perf_ledger.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace prosper::diagnostics::perf;

const AlarmFiring* find(const std::vector<AlarmFiring>& alarms) {
    const auto found = std::ranges::find_if(alarms, [](const auto& alarm) {
        return std::string_view(alarm.rule) == "missing-register-read";
    });
    return found == alarms.end() ? nullptr : &*found;
}
std::atomic<uint64_t>& counter(Ledger& ledger, Counter which) {
    return ledger.counters[static_cast<size_t>(which)];
}
}   // namespace

TEST(MissingRegisterReadAlarm, FiresInItsFirstWindowAndNamesTheCauses) {
    Ledger ledger;
    AlarmEngine engine({.window_ns = 1'000'000'000, .log = nullptr});
    engine.on_flip(1'000'000'000, ledger, 60);
    counter(ledger, Counter::MissingReadPrograms) = 2;
    counter(ledger, Counter::MissingReadsLaunchUnknown) = 1;
    counter(ledger, Counter::MissingReadsLostWrite) = 6;
    const auto alarms = engine.on_flip(2'000'000'000, ledger, 60);
    const AlarmFiring* alarm = find(alarms);
    ASSERT_NE(alarm, nullptr);
    EXPECT_EQ(alarm->value, 2);
    EXPECT_NE(alarm->detail.find("reads=7 never-loaded=0 launch-unsupplied=0 launch-unknown=1 "
                                 "lost-write=6"),
              std::string::npos)
        << alarm->detail;
}

TEST(MissingRegisterReadAlarm, CheckedProgramsWithoutOneStayQuiet) {
    WindowSample window;
    window.seconds = 5;
    EXPECT_FALSE(rule_has_data("missing-register-read", window));
    window.counters[static_cast<size_t>(Counter::ArbitraryPlaceholderChecks)] = 3;
    EXPECT_TRUE(rule_has_data("missing-register-read", window));
    EXPECT_EQ(find(evaluate_rules(window, {})), nullptr);
}

TEST(MissingRegisterReadAlarm, ANoteCountsEachCauseSeparately) {
    const auto before = [](Counter which) {
        return ledger().counters[static_cast<size_t>(which)].load();
    };
    const auto programs = before(Counter::MissingReadPrograms);
    const auto never = before(Counter::MissingReadsNeverLoaded);
    const auto lost = before(Counter::MissingReadsLostWrite);
    note_missing_register_reads(0x1000,
                                {.stage = "compute", .reads = {2, 0, 0, 3}, .sites = "s4@1"});
    EXPECT_EQ(before(Counter::MissingReadPrograms), programs + 1);
    EXPECT_EQ(before(Counter::MissingReadsNeverLoaded), never + 2);
    EXPECT_EQ(before(Counter::MissingReadsLostWrite), lost + 3);
}

TEST(MissingRegisterReadAlarm, TheSummaryNamesProgramsAndSaysHowManyItLeftOut) {
    MissingReadInventory programs;
    programs[0x549700] = {.stage = "fragment",
                          .compilations = 2,
                          .reads = {0, 0, 1, 0},
                          .sites = "s4@12:launch-unknown"};
    programs[0x549800] = {
        .stage = "compute", .compilations = 1, .reads = {0, 0, 0, 1}, .sites = "x"};
    const auto all = format_missing_read_summary(programs, 2);
    EXPECT_NE(all.find("program=0x549700 stage=fragment compilations=2 reads=1"), std::string::npos)
        << all;
    EXPECT_NE(all.find("first=s4@12:launch-unknown"), std::string::npos);
    EXPECT_EQ(all.find("programs-not-listed"), std::string::npos);
    const auto some = format_missing_read_summary(programs, 1);
    EXPECT_EQ(some.find("0x549800"), std::string::npos);
    EXPECT_NE(some.find("programs-not-listed=1"), std::string::npos);
    EXPECT_TRUE(format_missing_read_summary({}, 2).empty());
}
