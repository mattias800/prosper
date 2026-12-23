// Which form a dispatcher region takes, and that each reason for keeping the switch is reported.
// What the two forms compute is test_dispatch_forms' question.
#include "fixtures/dispatcher_route.hpp"
#include "gpu/recompiler/dispatcher/dispatcher_matrix.hpp"
#include "gpu/recompiler/dispatcher/region_form.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {
namespace matrix = prosper::test::dispatcher;
namespace witnesses = prosper::test::cfg_services;
using matrix::Words;
using prosper::gpu::dispatcher::RegionFormCapture;
using prosper::gpu::dispatcher::RegionFormRecord;
using prosper::gpu::dispatcher::switch_reason_name;
using prosper::gpu::dispatcher::SwitchFormScope;
using prosper::gpu::dispatcher::SwitchReason;
using prosper::test::dispatcher_regions;

constexpr matrix::Variant kNative{.wave = 64, .native = 64};
constexpr uint32_t kCompare = 0xbf068080u;   // s_cmp_eq_u32 0, 0
constexpr uint32_t kMove = 0x7e0c0301u;   // v_mov_b32 v6, v1
constexpr uint32_t kEnd = 0xbf810000u, kTrap = 0xbf920002u;
constexpr uint32_t branch(uint32_t opcode, int32_t offset) {
    return 0xbf800000u | opcode << 16 | (static_cast<uint32_t>(offset) & 0xffffu);
}

struct Built {
    matrix::Compiled compiled;
    std::vector<RegionFormRecord> regions;
};
Built build(const Words& code, const matrix::Variant& variant = kNative) {
    const RegionFormCapture capture;
    Built built;
    built.compiled = matrix::compile_compute(code, variant);
    built.regions = capture.records();
    return built;
}

void expect_switch(const Words& code, SwitchReason reason,
                   const matrix::Variant& variant = kNative) {
    const auto built = build(code, variant);
    ASSERT_EQ(built.regions.size(), 1u) << built.compiled.rejection;
    EXPECT_STREQ(switch_reason_name(built.regions[0].reason), switch_reason_name(reason));
    EXPECT_FALSE(built.compiled.module.empty()) << built.compiled.rejection;
    EXPECT_EQ(dispatcher_regions(built.compiled.module).switched, 1u);
    EXPECT_EQ(dispatcher_regions(built.compiled.module).structured, 0u);
}

TEST(RegionForm, AWaveInOneSubgroupIsStructuredAndTheModuleSaysSo) {
    const auto built = build({kCompare, branch(0x04, 1), kMove, kEnd});
    ASSERT_EQ(built.regions.size(), 1u);
    EXPECT_TRUE(built.regions[0].structured()) << switch_reason_name(built.regions[0].reason);
    EXPECT_EQ(built.regions[0].ifs, 1u);
    EXPECT_EQ(dispatcher_regions(built.compiled.module).structured, 1u);
    EXPECT_EQ(dispatcher_regions(built.compiled.module).switched, 0u);
}

TEST(RegionForm, TwoEndsShareOneExit) {
    // if (c) { v6 = v1; trap } v6 = v1; end
    const auto built = build({kCompare, branch(0x04, 2), kMove, kTrap, kMove, kEnd});
    ASSERT_EQ(built.regions.size(), 1u);
    EXPECT_TRUE(built.regions[0].structured()) << built.regions[0].detail;
}

TEST(RegionForm, EachReasonForTheSwitchIsReported) {
    expect_switch({kMove, kEnd}, SwitchReason::Synchronized, {.wave = 64, .native = 0});
    expect_switch({kCompare, branch(0x05, 2), kMove, kEnd, kEnd}, SwitchReason::ExitPastEnd);
    expect_switch({branch(0x02, 1), kMove, kMove, kEnd}, SwitchReason::DeadGroups);
    // A loop of two blocks that is entered at both.
    expect_switch({kCompare, branch(0x05, 1), kMove, kMove, kCompare, branch(0x05, -4), kEnd},
                  SwitchReason::Nesting);
    const SwitchFormScope scope;
    expect_switch({kMove, kEnd}, SwitchReason::Requested);
}

TEST(RegionForm, ATripBoundKeepsTheLoopItCounts) {
    {
        prosper::gpu::ComputeTripBoundSettings settings;
        settings.bound = 16;
        settings.only_phase = 0;
        const prosper::gpu::TripBoundOperation armed(settings);
        expect_switch({kMove, kEnd}, SwitchReason::TripBound);
    }
    EXPECT_TRUE(build({kMove, kEnd}).regions.at(0).structured());
}

// A fragment lane may wait in another case, and the phase of such a service reads it there.
TEST(RegionForm, AGraphicsPhaseKeepsTheSwitch) {
    witnesses::publish_support();
    const auto& all = witnesses::witnesses();
    const auto witness = std::ranges::find(
        all, prosper::gpu::ir::cfg::ServiceKind::FragmentDppMinRowShr, &witnesses::Witness::target);
    ASSERT_NE(witness, all.end());
    const RegionFormCapture capture;
    EXPECT_FALSE(matrix::compile_witness(*witness).module.empty());
    ASSERT_EQ(capture.records().size(), 1u);
    EXPECT_TRUE(capture.records()[0].graphics);
    EXPECT_STREQ(switch_reason_name(capture.records()[0].reason),
                 switch_reason_name(SwitchReason::SubgroupPhase));
}

// The form never decides whether a program compiles, and a region that keeps the switch is
// emitted word for word as before.
TEST(RegionForm, TheFormChangesNoVerdictAndNoSynchronizedModule) {
    size_t structured = 0, accepted = 0;
    for (const auto& body : matrix::bodies())
        for (uint32_t frame = 0; frame < static_cast<uint32_t>(matrix::Frame::Count); ++frame)
            for (const auto& variant : matrix::compute_variants()) {
                const auto shape = static_cast<matrix::Frame>(frame);
                const auto code = matrix::program(body, shape, variant.wave);
                const auto chosen = build(code, variant);
                const SwitchFormScope scope;
                const auto switched = build(code, variant);
                SCOPED_TRACE(std::string(body.name) + '/' + matrix::frame_name(shape) + '/' +
                             variant.name());
                EXPECT_EQ(chosen.compiled.rejection, switched.compiled.rejection);
                EXPECT_EQ(chosen.compiled.reached, switched.compiled.reached);
                ASSERT_EQ(chosen.compiled.module.empty(), switched.compiled.module.empty());
                if (chosen.compiled.module.empty()) continue;
                ++accepted;
                ASSERT_EQ(chosen.regions.size(), 1u);
                if (chosen.regions[0].structured())
                    ++structured;
                else
                    EXPECT_EQ(chosen.compiled.module, switched.compiled.module);
            }
    EXPECT_GT(structured, 200u);
    EXPECT_GT(accepted, structured);
}

}   // namespace
