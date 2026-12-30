// Which guest draws a graphics submission holds, for the gpu-lost alarm. Included inside
// prosper::test after BackendDraw, like backend_draw.h.
#pragma once

class BackendBatchWork {
public:
    void add(std::span<const BackendDraw> draws) {
        if (draws.empty()) return;
        if (!work_.draws) {
            work_.kind = prosper::diagnostics::perf::GpuWork::Kind::Draws;
            work_.program = draws.front().fs_guest_addr;
            work_.submit = draws.front().source_submit;
            work_.index = draws.front().draw_index;
        }
        work_.last_program = draws.back().fs_guest_addr;
        work_.draws += draws.size();
    }
    void waited(uint64_t ns, VkResult result) const {   // #3948 stage 0
        if (!prosper::diagnostics::perf::enabled()) return;
        prosper::diagnostics::perf::add_cost(prosper::diagnostics::perf::Cost::GpuWaitGraphics, ns);
        prosper::diagnostics::perf::note_gpu_wait(work_, static_cast<double>(ns) / 1e6,
                                                  result == VK_SUCCESS);
    }
    // `result` is a BackendSubmissionBatchResult, which is declared after this header. A call that
    // the shutdown gate refused has the same result code and is not a loss.
    void lost(const auto& result) const {
        using Origin = std::remove_cvref_t<decltype(result.submit_origin)>;
        if (result.submit_origin == Origin::ShutdownGateRefused ||
            result.idle_origin == Origin::ShutdownGateRefused)
            return;
        prosper::diagnostics::perf::note_gpu_loss(
            work_, result.submit_result == VK_SUCCESS ? "graphics-wait" : "graphics-submit",
            prosper::host::last_gpu_completion());
    }

private:
    prosper::diagnostics::perf::GpuWork work_;
};
