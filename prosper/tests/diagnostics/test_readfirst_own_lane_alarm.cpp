// A program with an own-lane v_readfirstlane_b32 fires at once; checked programs without one do not.
#include "diagnostics/perf/perf_alarm_rules.hpp"
#include "diagnostics/perf/perf_alarms.hpp"
#include "diagnostics/perf/perf_ledger.hpp"
#include "diagnostics/perf/readfirst_own_lane.hpp"
#include "gpu/recompiler/rdna2_readfirst_route.hpp"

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
using prosper::gpu::ReadfirstRoute;
using prosper::gpu::ReadfirstSite;

const AlarmFiring* find(const std::vector<AlarmFiring>& alarms) {
    const auto found = std::ranges::find_if(alarms, [](const auto& alarm) {
        return std::string_view(alarm.rule) == "readfirstlane-own-lane";
    });
    return found == alarms.end() ? nullptr : &*found;
}
uint64_t count(Counter which) {
    return ledger().counters[static_cast<size_t>(which)].load();
}
}   // namespace

TEST(ReadfirstOwnLaneAlarm, FiresInItsFirstWindow) {
    Ledger ledger;
    AlarmEngine engine({.window_ns = 1'000'000'000, .log = nullptr});
    engine.on_flip(1'000'000'000, ledger, 60);
    ledger.counters[static_cast<size_t>(Counter::OwnLaneReadfirstPrograms)] = 2;
    ledger.counters[static_cast<size_t>(Counter::OwnLaneReadfirstSites)] = 7;
    const auto alarms = engine.on_flip(2'000'000'000, ledger, 60);
    const AlarmFiring* alarm = find(alarms);
    ASSERT_NE(alarm, nullptr);
    EXPECT_EQ(alarm->value, 2);
    EXPECT_NE(alarm->detail.find("reads=7"), std::string::npos) << alarm->detail;
}

TEST(ReadfirstOwnLaneAlarm, CheckedProgramsWithoutOneStayQuiet) {
    WindowSample window;
    window.seconds = 5;
    EXPECT_FALSE(rule_has_data("readfirstlane-own-lane", window));
    window.counters[static_cast<size_t>(Counter::ArbitraryPlaceholderChecks)] = 3;
    EXPECT_TRUE(rule_has_data("readfirstlane-own-lane", window));
    EXPECT_EQ(find(evaluate_rules(window, {})), nullptr);
}

TEST(ReadfirstOwnLaneAlarm, OnlyTheOwnLaneRouteCounts) {
    const auto programs = count(Counter::OwnLaneReadfirstPrograms);
    const auto sites = count(Counter::OwnLaneReadfirstSites);
    const std::vector<ReadfirstSite> right = {{4, 1, 2, ReadfirstRoute::Wave},
                                              {5, 1, 2, ReadfirstRoute::EqualLanes},
                                              {6, 1, 2, ReadfirstRoute::Waterfall}};
    prosper::gpu::observe_readfirst_sites("compute", 0x1000, 64, right);
    EXPECT_EQ(count(Counter::OwnLaneReadfirstPrograms), programs);
    auto wrong = right;
    wrong.push_back({7, 1, 2, ReadfirstRoute::OwnLane});
    wrong.push_back({8, 3, 4, ReadfirstRoute::OwnLane});
    prosper::gpu::observe_readfirst_sites("compute", 0x1000, 64, wrong);
    EXPECT_EQ(count(Counter::OwnLaneReadfirstPrograms), programs + 1);
    EXPECT_EQ(count(Counter::OwnLaneReadfirstSites), sites + 2);
}

TEST(ReadfirstOwnLaneAlarm, TheSummaryNamesProgramsAndSaysHowManyItLeftOut) {
    OwnLaneReadInventory programs;
    programs[0x549700] = {
        .stage = "fragment", .wave_size = 64, .compilations = 2, .reads = 1, .sites = "s4=v2@12"};
    programs[0x549800] = {
        .stage = "compute", .wave_size = 32, .compilations = 1, .reads = 3, .sites = "x"};
    const auto all = format_own_lane_readfirst_summary(programs, 2);
    EXPECT_NE(all.find("program=0x549700 stage=fragment wave=64 reads=1 first=s4=v2@12 "
                       "compilations=2"),
              std::string::npos)
        << all;
    EXPECT_EQ(all.find("programs-not-listed"), std::string::npos);
    const auto some = format_own_lane_readfirst_summary(programs, 1);
    EXPECT_EQ(some.find("0x549800"), std::string::npos);
    EXPECT_NE(some.find("programs-not-listed=1"), std::string::npos);
    EXPECT_TRUE(format_own_lane_readfirst_summary({}, 2).empty());
}
