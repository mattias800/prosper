// region_comparison.hpp -- one region's plan facts against one WordFacts (dispatch_fact_census.hpp).
#pragma once

#include "gpu/recompiler/dispatcher/shadow/dispatch_fact_census.hpp"
#include "gpu/recompiler/dispatcher/shadow/entry_readers.hpp"
#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <functional>
#include <map>
#include <memory>
#include <optional>

namespace prosper::gpu::dispatcher::shadow {

// The region as the analysis sees it: the dispatcher's own blocks, entered from `initial`.
struct RegionFacts {
    RegionFacts(const SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                const DispatchPlan& plan);
    std::unique_ptr<ir::analysis::WordFacts>
    solve(const ir::analysis::WordFactAblations& ablate) const;

    std::span<const Rdna2Inst> ins;
    ir::cfg::GuestCfg cfg;
    ir::cfg::ExecValues values;
    ir::analysis::WordFacts::EntryFact entry;
    ir::analysis::WordFactOptions options;
    std::unique_ptr<ir::analysis::WordFacts> facts;
};

class RegionComparison {
public:
    RegionComparison(const RegionFacts& region, const DispatchPlan& plan,
                     DispatchFactCensus& census, FactRegion& record)
        : region_(region), facts_(*region.facts), plan_(plan), census_(census), record_(record) {}

    void block_entries();
    void pc_proofs();

private:
    // Asks one solver (the analysis, or an ablation of it) the case's question.
    using Question = std::function<Validity(const ir::analysis::WordFacts&)>;
    void compare(FactCase asked, uint32_t inst, bool in_block, const Question& question);
    void explain_better(FactCase& asked, const Question& question);
    void explain_worse(FactCase& asked, uint32_t inst, bool in_block);
    void reader(uint32_t block, const EntryReader& reader);
    void proof(FactField field, uint32_t inst, bool plan_proves, WordId word,
               const Question& question);
    FactGap gap_at(const std::string& origin) const;

    const RegionFacts& region_;
    const ir::analysis::WordFacts& facts_;
    const DispatchPlan& plan_;
    DispatchFactCensus& census_;
    FactRegion& record_;
    std::map<int, std::unique_ptr<ir::analysis::WordFacts>> ablated_;
};

}   // namespace prosper::gpu::dispatcher::shadow
