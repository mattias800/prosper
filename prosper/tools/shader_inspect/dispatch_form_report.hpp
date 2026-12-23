// dispatch_form_report.hpp -- `shader_inspect --dispatch-form`: for each CFG dispatcher region the
// recompile built, whether it became structured control flow or a loop around a switch, and why
// (src/gpu/recompiler/dispatcher/region_form.hpp). Printed when main returns, whichever mode
// produced the recompile; the sentinel counts the regions by reason.
#pragma once

#include "gpu/recompiler/dispatcher/region_form.hpp"

#include <array>
#include <cstddef>
#include <cstdio>

namespace prosper::tools {

struct DispatchFormReport {
    gpu::dispatcher::RegionFormCapture capture;
    DispatchFormReport() = default;
    DispatchFormReport(const DispatchFormReport&) = delete;
    DispatchFormReport& operator=(const DispatchFormReport&) = delete;
    ~DispatchFormReport() {
        using gpu::dispatcher::SwitchReason;
        std::array<size_t, static_cast<size_t>(SwitchReason::Count)> counts{};
        for (const auto& form : capture.records()) {
            ++counts[static_cast<size_t>(form.reason)];
            std::printf("dispatch-form entry=%u form=%s groups=%zu", form.entry_pc,
                        form.structured() ? "structured" : "switch", form.groups);
            if (form.structured())
                std::printf(" loops=%u ifs=%u", form.loops, form.ifs);
            else
                std::printf(" reason=%s", gpu::dispatcher::switch_reason_name(form.reason));
            if (!form.detail.empty()) std::printf(" detail=\"%s\"", form.detail.c_str());
            std::printf("\n");
        }
        std::printf("dispatch-form-end regions=%zu structured=%zu", capture.records().size(),
                    counts[0]);
        for (size_t reason = 1; reason < counts.size(); ++reason)
            if (counts[reason])
                std::printf(" %s=%zu",
                            gpu::dispatcher::switch_reason_name(static_cast<SwitchReason>(reason)),
                            counts[reason]);
        std::printf("\n");
    }
};

}   // namespace prosper::tools
