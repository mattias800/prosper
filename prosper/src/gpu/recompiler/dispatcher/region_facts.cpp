// region_facts.cpp -- see region_facts.hpp.
#include "gpu/recompiler/dispatcher/region_facts.hpp"

#include "gpu/recompiler/dispatcher/region_entry.hpp"
#include "gpu/recompiler/ir/analysis/spill_slots.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <utility>

namespace prosper::gpu::dispatcher {

using namespace ir::analysis;

namespace {

ir::cfg::ExecValues dispatcher_exec_values(const ir::cfg::GuestCfg& cfg,
                                           std::span<const Rdna2Inst> ins, uint32_t wave_size) {
    return ir::cfg::build_exec_values(cfg, ins,
                                      {.dispatch_reloads = true,
                                       .ancestor_relations = true,
                                       .mask_halves = wave_size == 64,
                                       .wave32_masks = wave_size == 32});
}

// CONFIDENCE: HIGH -- recompile_fragment_packet loads VCC and SCC from the packet where the packet
// has them and leaves them without an id where it does not; it refuses a program that needs one it
// lacks. No other shell has a launch value for either (region_entry).
void enter_packet(const RegState& initial, RegionEntry& entry) {
    if (initial.scc) entry.words[kSccWord] = uniform_fact(Validity::Defined);
    for (const WordId word : {kVccWord, static_cast<WordId>(kVccWord + 1)})
        if (initial.vcc) entry.words[word] = uniform_fact(Validity::Defined);
}

}   // namespace

RegionFacts::RegionFacts(const SpirvCompute& b, const DispatchRequest& request,
                         const RegState& initial, const DispatchPlan& plan, bool guest_words)
    : ins(request.ins) {
    cfg = ir::cfg::build_guest_cfg(ins,
                                   {.split_at_services = true,
                                    .services = &plan.services.service_pcs,
                                    .linearized = plan.shape.graphics ? &request.safe : nullptr});
    if (cfg.blocks.size() != plan.blocks.starts.size()) return;   // plan_blocks kept its own graph
    values = dispatcher_exec_values(cfg, ins, b.wave_size);
    RegionEntry from = region_entry(initial, b.wave_size, plan.registers.direct_descriptor_sregs);
    if (b.is_fragment_packet() && ins.front().pc == 0) enter_packet(initial, from);
    options = from.options;
    options.addtid_is_spill_slot = !b.is_compute;   // as the lowering has it
    options.lanes_from_zero = b.is_compute && !b.is_fragment_packet();
    // The launch profile is a compute program's alone: a primitive shader's v0 is something else.
    const auto& [x, y, z] = b.guest_compute_launch.local;
    if (options.lanes_from_zero && ins.front().pc == 0)
        options.v0_at_entry = ir::analysis::lane_number_in_v0(x, y, z, b.wave_size);
    options.guest_words = guest_words;
    options.allocated_vgprs = b.allocated_vgprs;
    options.followed_slots = options.entry_slots;
    for (const auto& in : ins)
        if (const int lane = constant_lane(in, b.wave_size); lane >= 0 && in.opcode == 0x361)
            options.followed_slots.insert(lane_slot(in.dst.value, lane));
    entry = from.fact();
    facts = solve({});
    bound_relative_accesses(b.allocated_vgprs);
}

// The bounds follow from the EXEC relations alone, so one more solve is enough to use them.
void RegionFacts::bound_relative_accesses(uint32_t allocated_vgprs) {
    IndexRanges ranges = relative_index_ranges(cfg, ins, *facts);
    // CONFIDENCE: HIGH -- a source past the allocation is VGPR0 and a destination there is none
    // (ISA 70648 3.6.1): neither is the register this names.
    std::erase_if(ranges, [&](const auto& known) {
        const auto in = std::ranges::find(ins, known.first, &Rdna2Inst::pc);
        const bool reads = rdna2_instruction_effects(*in).m0_relative == Rdna2M0Relative::Source;
        const int base = reads ? in->src[0].value : in->dst.value;
        return allocated_vgprs &&
               static_cast<uint32_t>(base) + known.second.last >= allocated_vgprs;
    });
    if (ranges.empty()) return;
    options.relative_indices = std::move(ranges);
    facts = solve({});
}

std::unique_ptr<WordFacts> RegionFacts::solve(const WordFactAblations& ablate) const {
    WordFactOptions with = options;
    with.ablations = ablate;
    return std::make_unique<WordFacts>(cfg, ins, values, entry, with);
}

}   // namespace prosper::gpu::dispatcher
