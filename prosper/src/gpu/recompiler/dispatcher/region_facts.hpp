// region_facts.hpp -- one dispatcher region solved by the validity analysis: the region's own
// blocks, entered from the register file the dispatcher starts from.
#pragma once

#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <memory>
#include <span>

namespace prosper::gpu::dispatcher {

struct RegionFacts {
    // Needs the shape, the services, the blocks and the registers of `plan`. `guest_words` as in
    // WordFactOptions.
    RegionFacts(const SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                const DispatchPlan& plan, bool guest_words);
    std::unique_ptr<ir::analysis::WordFacts>
    solve(const ir::analysis::WordFactAblations& ablate) const;

    std::span<const Rdna2Inst> ins;
    ir::cfg::GuestCfg cfg;
    ir::cfg::ExecValues values;
    ir::analysis::WordFacts::EntryFact entry;
    ir::analysis::WordFactOptions options;
    std::unique_ptr<ir::analysis::WordFacts> facts;   // null: plan_blocks kept a graph of its own

private:
    void bound_relative_accesses(uint32_t allocated_vgprs);
};

}   // namespace prosper::gpu::dispatcher
