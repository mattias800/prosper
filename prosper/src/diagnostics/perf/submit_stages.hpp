#pragma once
// Where the time of a guest submit goes, without gaps: every nanosecond between the start and the end
// of a submit belongs to exactly one stage, so what no counter explains still shows up as the stage it
// happened in. The stages of perf_ledger.hpp overlap and leave gaps; on Kena they explained 70 of
// 314 ms per frame.
//
// SubmitStageScope starts a stage on this thread and gives the time back to the stage around it when
// it ends. The outermost one opens the submit. Two clock reads each: for a pass or a dispatch, not for
// a draw.

#include "diagnostics/perf/perf_ledger.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace prosper::diagnostics::perf {

enum class SubmitStage : uint8_t {
    Commands,   // reading command buffers, memory effects, everything not named below
    Realize,   // turning draws into something to render: register state, shader tables, compiling
    Resources,   // the renderer's frontend: targets, textures, buffers of a pass
    Record,   // the renderer's backend: pipelines, descriptors, Vulkan commands
    Dispatch,   // compute dispatches, from their resources to the submit
    GpuWait,   // blocked on a fence, whoever asked
    Count
};
constexpr size_t kSubmitStageCount = static_cast<size_t>(SubmitStage::Count);

class SubmitStageScope {
public:
    explicit SubmitStageScope(SubmitStage stage);
    // Only within a submit: a renderer that a test or a replay calls has none.
    static SubmitStageScope within(SubmitStage stage);
    ~SubmitStageScope();
    SubmitStageScope(const SubmitStageScope&) = delete;
    SubmitStageScope& operator=(const SubmitStageScope&) = delete;

private:
    SubmitStageScope(SubmitStage stage, bool opens);
    int outer_ = -1;   // the stage to go back to
    bool counts_ = false;
};

// Says what the waits below it are for: the time in GpuWait is also counted under the outermost
// reason, a string literal. A wait that nobody explains counts as "unexplained".
class GpuWaitReason {
public:
    explicit GpuWaitReason(const char* reason);
    ~GpuWaitReason();
    GpuWaitReason(const GpuWaitReason&) = delete;
    GpuWaitReason& operator=(const GpuWaitReason&) = delete;

private:
    bool outermost_;
};
struct GpuWaitTotal {
    std::string reason;
    uint64_t ns = 0, waits = 0;
};
std::vector<GpuWaitTotal> gpu_wait_totals();   // longest first
// Empty without flips or without a wait.
std::string format_gpu_waits(const std::vector<GpuWaitTotal>& totals, uint64_t flips);

struct SubmitStageTotals {
    std::array<uint64_t, kSubmitStageCount> ns{};
    std::array<uint64_t, kSubmitStageCount> entered{};
};
SubmitStageTotals submit_stage_totals();
// Empty without flips or without a submit.
std::string format_submit_stages(const SubmitStageTotals& totals, uint64_t flips, double seconds);

}   // namespace prosper::diagnostics::perf
