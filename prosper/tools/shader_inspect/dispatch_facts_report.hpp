// dispatch_facts_report.hpp -- `shader_inspect --cfg-dispatch-facts`: prints, when it is destroyed,
// the comparison of the CFG dispatcher's plan facts with the validity analysis
// (src/gpu/recompiler/dispatcher/shadow/dispatch_fact_census.hpp).
#pragma once

#include "gpu/recompiler/dispatcher/shadow/dispatch_fact_census.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"

#include <cstdio>

namespace prosper::tools {

struct DispatchFactsReport {
    gpu::dispatcher::shadow::DispatchFactCensus census;

    DispatchFactsReport() = default;
    DispatchFactsReport(const DispatchFactsReport&) = delete;
    DispatchFactsReport& operator=(const DispatchFactsReport&) = delete;
    ~DispatchFactsReport() {
        using namespace gpu::dispatcher::shadow;
        using namespace gpu::ir::analysis;
        for (const FactCase& c : census.cases())
            std::printf("cfg-dispatch-facts case=%s field=%s gap=%s pc=%u entry=%u word=%s%s "
                        "plan=%s analysis=%s effect=%s resource=%d reason=\"%s\"\n",
                        word_compare_name(c.compare), fact_field_name(c.field),
                        fact_gap_name(c.gap), c.pc, c.block_pc, word_name(c.word).c_str(),
                        c.pair ? ":pair" : "", validity_name(c.plan), validity_name(c.analysis),
                        fact_effect_name(fact_effect(c)), c.resource ? 1 : 0, c.reason.c_str());
        size_t compared = 0, refused = 0, equal = 0;
        for (const FactRegion& r : census.regions()) {
            compared += r.compared ? 1 : 0;
            refused += r.refused ? 1 : 0;
            equal += r.equal;
            std::printf("cfg-dispatch-facts region pc=%u resumed=%d wave=%u blocks=%u status=%s "
                        "equal=%zu facts-us=%.1f\n",
                        r.pc, r.resumed ? 1 : 0, r.wave_size, r.blocks,
                        r.compared  ? "compared"
                        : r.refused ? "refused"
                                    : "untracked",
                        r.equal, r.microseconds);
        }
        std::printf("cfg-dispatch-facts-end regions=%zu compared=%zu refused=%zu equal=%zu "
                    "cases=%zu\n",
                    census.regions().size(), compared, refused, equal, census.cases().size());
        std::fflush(stdout);
    }
};

}   // namespace prosper::tools
