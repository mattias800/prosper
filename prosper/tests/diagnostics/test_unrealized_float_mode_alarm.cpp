// A program whose launch FLOAT_MODE the host may ignore fires at once; realized ones do not.
#include "diagnostics/perf/perf_alarm_rules.hpp"
#include "diagnostics/perf/perf_alarms.hpp"
#include "diagnostics/perf/perf_ledger.hpp"
#include "diagnostics/perf/unrealized_float_mode.hpp"
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace prosper::diagnostics::perf;
namespace gpu = prosper::gpu;

const AlarmFiring* find(const std::vector<AlarmFiring>& alarms) {
    const auto found = std::ranges::find_if(alarms, [](const auto& alarm) {
        return std::string_view(alarm.rule) == "float-mode-unrealized";
    });
    return found == alarms.end() ? nullptr : &*found;
}
uint64_t count(Counter which) {
    return ledger().counters[static_cast<size_t>(which)].load();
}
class UnrealizedFloatModeAlarm : public testing::Test {
protected:
    void SetUp() override { gpu::reset_float_mode_support_for_test(); }
    void TearDown() override { gpu::reset_float_mode_support_for_test(); }
};
// v_add_f32 v0, 1.0, v0 ; exp mrt0 v0, v0, v0, v0 done vm ; s_endpgm, after v0 = 2.0.
constexpr std::array<uint32_t, 5> kAdd = {0x7e0002f4u, 0x060000f2u, 0xf800180fu, 0u, 0xbf810000u};

std::vector<uint32_t> compile(gpu::FragmentFloatMode mode) {
    return gpu::recompile_fragment(kAdd.data(), kAdd.size(), nullptr, nullptr, UINT32_MAX, nullptr,
                                   false, {gpu::RecompileDiagnosticStage::Fragment, 0x7700}, mode);
}
}   // namespace

TEST_F(UnrealizedFloatModeAlarm, FiresInItsFirstWindow) {
    Ledger ledger;
    AlarmEngine engine({.window_ns = 1'000'000'000, .log = nullptr});
    engine.on_flip(1'000'000'000, ledger, 60);
    ledger.counters[static_cast<size_t>(Counter::UnrealizedFloatModePrograms)] = 3;
    ledger.counters[static_cast<size_t>(Counter::UnrealizedFloatModeUnknown)] = 1;
    const auto alarms = engine.on_flip(2'000'000'000, ledger, 60);
    const AlarmFiring* alarm = find(alarms);
    ASSERT_NE(alarm, nullptr);
    EXPECT_EQ(alarm->value, 3);
    EXPECT_NE(alarm->detail.find("launch-mode-unknown=1"), std::string::npos) << alarm->detail;
}

TEST_F(UnrealizedFloatModeAlarm, CheckedProgramsWithoutOneStayQuiet) {
    WindowSample window;
    window.seconds = 5;
    EXPECT_FALSE(rule_has_data("float-mode-unrealized", window));
    window.counters[static_cast<size_t>(Counter::ArbitraryPlaceholderChecks)] = 3;
    EXPECT_TRUE(rule_has_data("float-mode-unrealized", window));
    EXPECT_EQ(find(evaluate_rules(window, {})), nullptr);
}

TEST_F(UnrealizedFloatModeAlarm, ACompiledProgramCountsOnlyWhereItsModeIsNotRealized) {
    const auto programs = [] { return count(Counter::UnrealizedFloatModePrograms); };
    const auto unknown = [] { return count(Counter::UnrealizedFloatModeUnknown); };
    auto before = programs();
    const auto unknown_before = unknown();
    ASSERT_FALSE(compile({true, 0xc0}).empty());   // no device has published
    EXPECT_EQ(programs(), before + 1);

    gpu::publish_float_mode_support(gpu::kFloatModeSupportAll);
    before = programs();
    ASSERT_FALSE(compile({true, 0xc0}).empty());
    EXPECT_EQ(programs(), before);
    ASSERT_FALSE(compile({true, 0xd0}).empty());   // FP_DENORM[1:0]=1 has no SPIR-V mode
    EXPECT_EQ(programs(), before + 1);
    EXPECT_EQ(unknown(), unknown_before);
    ASSERT_FALSE(compile({}).empty());
    EXPECT_EQ(programs(), before + 2);
    EXPECT_EQ(unknown(), unknown_before + 1);
}

TEST_F(UnrealizedFloatModeAlarm, TheSummaryNamesProgramsAndSaysHowManyItLeftOut) {
    UnrealizedFloatInventory programs;
    programs[0x549700] = {.stage = "fragment",
                          .mode = "0xc0",
                          .missing = "shaderDenormFlushToZeroFloat32",
                          .compilations = 2};
    programs[0x549800] = {
        .stage = "vertex", .mode = "unknown", .missing = "launch-FLOAT_MODE", .compilations = 1};
    const auto all = format_unrealized_float_summary(programs, 2);
    EXPECT_NE(all.find("program=0x549700 stage=fragment float-mode=0xc0 "
                       "missing=shaderDenormFlushToZeroFloat32 compilations=2"),
              std::string::npos)
        << all;
    EXPECT_EQ(all.find("programs-not-listed"), std::string::npos);
    const auto some = format_unrealized_float_summary(programs, 1);
    EXPECT_EQ(some.find("0x549800"), std::string::npos);
    EXPECT_NE(some.find("programs-not-listed=1"), std::string::npos);
    EXPECT_TRUE(format_unrealized_float_summary({}, 2).empty());
}
