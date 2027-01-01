// region_facts.cpp -- see region_facts.hpp.
#include "gpu/recompiler/dispatcher/region_facts.hpp"

#include "gpu/recompiler/dispatcher/region_entry.hpp"
#include "gpu/recompiler/ir/analysis/spill_slots.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_populated_exec.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <utility>
#include <vector>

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

// CONFIDENCE: HIGH -- a pixel or compute wave is launched with a lane on.
std::vector<uint32_t> readfirsts_with_a_lane_on(const SpirvCompute& b,
                                                std::span<const Rdna2Inst> ins) {
    const bool launched = ins.front().pc == 0 && (b.is_compute || b.is_fragment);
    const auto found = readfirst_with_a_lane_on(ins, launched);
    std::vector<uint32_t> pcs(found.begin(), found.end());
    std::ranges::sort(pcs);
    return pcs;
}

}   // namespace

RegionFacts::RegionFacts(const SpirvCompute& b, const DispatchRequest& request,
                         const RegState& initial, const DispatchPlan& plan)
    : ins(request.ins), cfg(plan.blocks.cfg) {
    values = dispatcher_exec_values(cfg, ins, b.wave_size);
    RegionEntry from = region_entry(initial, b.wave_size, plan.registers.direct_descriptor_sregs,
                                    unloaded_scalars_at(initial, ins.front().pc));
    if (b.is_fragment_packet() && ins.front().pc == 0) enter_packet(initial, from);
    options = from.options;
    options.addtid_is_spill_slot = !b.is_compute;   // as the lowering has it
    options.addtid_slots_unspilled = b.separate_addtid_spills && initial.lds_addtid.empty();
    options.lanes_from_zero = b.is_compute && !b.is_fragment_packet();
    // The launch profile is a compute program's alone: a primitive shader's v0 is something else.
    const auto& [x, y, z] = b.guest_compute_launch.local;
    if (options.lanes_from_zero && ins.front().pc == 0)
        options.v0_at_entry = ir::analysis::lane_number_in_v0(x, y, z, b.wave_size);
    options.guest_words = true;   // DispatchTags says what prosper holds
    options.allocated_vgprs = b.allocated_vgprs;
    options.chosen_buffer_reads.assign(b.chosen_buffer_reads.begin(), b.chosen_buffer_reads.end());
    options.never_empty_readfirsts = readfirsts_with_a_lane_on(b, ins);
    options.followed_slots = options.entry_slots;
    for (const auto& in : ins)
        if (const int lane = constant_lane(in, b.wave_size); lane >= 0 && in.opcode == 0x361)
            options.followed_slots.insert(lane_slot(in.dst.value, lane));
    entry = from.fact();
    solve();
    bound_relative_accesses(b.allocated_vgprs);
}

// The bounds follow from the EXEC relations alone, so one more solve is enough to use them.
void RegionFacts::bound_relative_accesses(uint32_t allocated_vgprs) {
    IndexRanges ranges = relative_index_ranges(cfg, ins, *facts, allocated_vgprs);
    if (ranges.empty()) return;
    options.relative_indices = std::move(ranges);
    solve();
}

void RegionFacts::solve() {
    facts = std::make_unique<WordFacts>(cfg, ins, values, entry, options);
}

}   // namespace prosper::gpu::dispatcher
