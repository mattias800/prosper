// dispatch_validity_report.hpp -- `shader_inspect --dispatch-validity=analysis`: recompiles one
// recorded program with the CFG dispatcher's validity answered by ir/analysis, and again with the
// dispatcher's own marks (src/gpu/recompiler/dispatcher/validity_source.hpp), and prints both.
#pragma once

#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include "gpu/recompiler/dispatcher/shadow/dispatch_fact_census.hpp"
#include "gpu/recompiler/dispatcher/validity_source.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace prosper::tools {

struct ValidityReplay {
    gpu::RefusedShaderReplay replay;
    size_t missing_reads = 0, regions = 0, fallbacks = 0;
    double solve_us = 0, analysis_us = 0;
};

inline ValidityReplay replay_with_validity(const std::vector<uint32_t>& words,
                                           const gpu::RefusedShaderInputs& inputs,
                                           gpu::dispatcher::ValiditySource source) {
    const gpu::dispatcher::shadow::DispatchFactCensus::Suspend census_pause;
    const gpu::MissingRegisterReadCapture reads;
    gpu::dispatcher::ValiditySourceScope scope(source);
    auto replay = gpu::replay_refused_shader_inputs(words, inputs, true);
    return {std::move(replay), reads.reads().size(), scope.regions,
            scope.fallbacks,   scope.microseconds,   scope.analysis_microseconds};
}

// `same-module` compares the bytes; `missing-reads` counts the guest registers a module reads as
// zero for want of a value, which has to stay zero for a program that only the analysis accepts.
inline void print_dispatch_validity(const std::vector<uint32_t>& words,
                                    const gpu::RefusedShaderInputs& inputs) {
    using gpu::dispatcher::ValiditySource;
    const ValidityReplay plan = replay_with_validity(words, inputs, ValiditySource::Plan);
    const ValidityReplay now = replay_with_validity(words, inputs, ValiditySource::Analysis);
    const auto line = [](const char* source, const ValidityReplay& r) {
        std::printf("dispatch-validity source=%s status=%s reject=\"%s\" regions=%zu fallbacks=%zu "
                    "missing-reads=%zu spirv_dwords=%zu solve-us=%.1f analysis-us=%.1f\n",
                    source, r.replay.produced ? "ok" : "rejected", r.replay.reject.c_str(),
                    r.regions, r.fallbacks, r.missing_reads, r.replay.spirv.size(), r.solve_us,
                    r.analysis_us);
    };
    line("plan", plan);
    line("analysis", now);
    std::printf(
        "dispatch-validity-end stage=%s same-verdict=%d same-module=%d\n", inputs.stage.c_str(),
        plan.replay.produced == now.replay.produced && plan.replay.reject == now.replay.reject,
        plan.replay.spirv == now.replay.spirv);
}

}   // namespace prosper::tools
