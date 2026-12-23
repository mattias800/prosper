// region_facts.cpp -- see region_facts.hpp.
#include "gpu/recompiler/dispatcher/region_facts.hpp"

#include "gpu/recompiler/dispatcher/region_entry.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu::dispatcher {

using namespace ir::analysis;

namespace {

ir::cfg::ExecValues dispatcher_exec_values(const ir::cfg::GuestCfg& cfg,
                                           std::span<const Rdna2Inst> ins) {
    return ir::cfg::build_exec_values(cfg, ins,
                                      {.dispatch_reloads = true, .ancestor_relations = true});
}

}   // namespace

RegionFacts::RegionFacts(const SpirvCompute& b, const DispatchRequest& request,
                         const RegState& initial, const DispatchPlan& plan)
    : ins(request.ins) {
    cfg = ir::cfg::build_guest_cfg(ins,
                                   {.split_at_services = true,
                                    .services = &plan.services.service_pcs,
                                    .linearized = plan.shape.graphics ? &request.safe : nullptr});
    if (cfg.blocks.size() != plan.blocks.starts.size()) return;   // plan_blocks kept its own graph
    values = dispatcher_exec_values(cfg, ins);
    const RegionEntry from =
        region_entry(initial, b.wave_size, plan.registers.direct_descriptor_sregs);
    options = from.options;
    options.addtid_is_spill_slot = !b.is_compute;   // as the lowering has it
    entry = from.fact();
    facts = solve({});
}

std::unique_ptr<WordFacts> RegionFacts::solve(const WordFactAblations& ablate) const {
    WordFactOptions with = options;
    with.ablations = ablate;
    return std::make_unique<WordFacts>(cfg, ins, values, entry, with);
}

}   // namespace prosper::gpu::dispatcher
