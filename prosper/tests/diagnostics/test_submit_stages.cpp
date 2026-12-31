// The time of a guest submit belongs to exactly one stage at a time, and to none outside a submit.
#include "diagnostics/perf/submit_stages.hpp"

#include <gtest/gtest.h>

using namespace prosper::diagnostics::perf;

namespace {
void spend(uint64_t ns) {
    for (const uint64_t from = now_ns(); now_ns() - from < ns;) {}
}
uint64_t in(const SubmitStageTotals& from, const SubmitStageTotals& to, SubmitStage stage) {
    return to.ns[static_cast<size_t>(stage)] - from.ns[static_cast<size_t>(stage)];
}

TEST(SubmitStages, TheStagesOfASubmitAddUpToAllOfIt) {
    const SubmitStageTotals before = submit_stage_totals();
    const uint64_t start = now_ns();
    {
        const SubmitStageScope submit(SubmitStage::Commands);
        spend(2'000'000);
        {
            const auto dispatch = SubmitStageScope::within(SubmitStage::Dispatch);
            spend(3'000'000);
            {
                const auto wait = SubmitStageScope::within(SubmitStage::GpuWait);
                spend(5'000'000);
            }
            const auto again = SubmitStageScope::within(SubmitStage::Dispatch);
            spend(1'000'000);
        }
    }
    const uint64_t took = now_ns() - start;
    const SubmitStageTotals after = submit_stage_totals();
    EXPECT_GE(in(before, after, SubmitStage::Commands), 2'000'000u);
    EXPECT_GE(in(before, after, SubmitStage::Dispatch), 4'000'000u);
    EXPECT_GE(in(before, after, SubmitStage::GpuWait), 5'000'000u);
    uint64_t all = 0;
    for (size_t i = 0; i < kSubmitStageCount; ++i) all += after.ns[i] - before.ns[i];
    EXPECT_LE(all, took) << "nothing is counted twice";
    EXPECT_GE(all, 11'000'000u);
}

TEST(SubmitStages, AWaitIsNamedByTheOutermostReason) {
    const auto of = [](const char* reason) {
        for (const GpuWaitTotal& total : gpu_wait_totals())
            if (total.reason == reason) return total;
        return GpuWaitTotal{};
    };
    {
        const SubmitStageScope submit(SubmitStage::Commands);
        {
            const GpuWaitReason outer("a copy");
            const GpuWaitReason inner("something within it");
            const auto wait = SubmitStageScope::within(SubmitStage::GpuWait);
            spend(2'000'000);
        }
        const auto wait = SubmitStageScope::within(SubmitStage::GpuWait);
        spend(1'000'000);
    }
    EXPECT_EQ(of("a copy").waits, 1u);
    EXPECT_GE(of("a copy").ns, 2'000'000u);
    EXPECT_EQ(of("something within it").waits, 0u);
    EXPECT_GE(of("unexplained").ns, 1'000'000u);
    EXPECT_EQ(format_gpu_waits({{"a copy", 6'000'000, 3}, {"a label", 1'000'000, 1}}, 2),
              "per flip, waiting for the GPU: a copy 3.00ms (1.5), a label 0.50ms (0.5)");
    EXPECT_EQ(format_gpu_waits({}, 2), "");
}

TEST(SubmitStages, OutsideASubmitNothingCounts) {
    const SubmitStageTotals before = submit_stage_totals();
    {
        const auto wait = SubmitStageScope::within(SubmitStage::GpuWait);
        spend(1'000'000);
    }
    EXPECT_EQ(submit_stage_totals().ns, before.ns);
}

TEST(SubmitStages, TheLineNamesTheLargestStageFirst) {
    SubmitStageTotals totals;
    totals.ns[static_cast<size_t>(SubmitStage::Commands)] = 20'000'000;
    totals.ns[static_cast<size_t>(SubmitStage::GpuWait)] = 60'000'000;
    totals.entered[static_cast<size_t>(SubmitStage::GpuWait)] = 30;
    EXPECT_TRUE(format_submit_stages(totals, 0, 1.0).empty());
    EXPECT_EQ(format_submit_stages(totals, 10, 1.0),
              "executing submits 8.00ms of 100.00ms per flip: gpu-wait 6.00ms (3.0), "
              "commands 2.00ms (0.0)");
}
}   // namespace
