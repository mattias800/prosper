// structured_groups.cpp -- the structured form of a dispatcher region.
#include "gpu/recompiler/dispatcher/structured_groups.hpp"

#include "gpu/recompiler/dispatcher/dispatch_case.hpp"
#include "gpu/recompiler/dispatcher/dispatch_emission.hpp"
#include "gpu/recompiler/dispatcher/services/cross_lane_services.hpp"
#include "gpu/recompiler/dispatcher/trip_bound.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <string>

namespace prosper::gpu::dispatcher {
namespace {

using ir::cfg::BlockStructure;
using ir::cfg::kNone;

// These phases run for every lane that is still in the loop, also for one parked in another case.
bool needs_graphics_phase(const DispatchPlan& plan) {
    const auto& services = plan.services;
    return plan.shape.graphics &&
           (!services.swizzle_pcs.empty() || !services.bpermute_event_for_pc.empty() ||
            !services.fragment_dpp_min_row_shr_pcs.empty() ||
            !plan.saved_mask_pairs.events.empty());
}

SwitchReason keeps_switch(const DispatchPlan& plan, const TripBound& trip_bound) {
    if (!plan.shape.direct_dispatch) return SwitchReason::Synchronized;
    if (switch_form_requested()) return SwitchReason::Requested;
    if (trip_bound.armed()) return SwitchReason::TripBound;
    if (needs_graphics_phase(plan)) return SwitchReason::SubgroupPhase;
    return SwitchReason::None;
}

// The guest pc a branch at the end of `block` goes to, when it is past the program's end.
bool leaves_past_end(const DispatchEmission& e, uint32_t block) {
    const auto& starts = e.plan.blocks.starts;
    const uint32_t hi = block + 1 < starts.size() ? starts[block + 1] : UINT32_MAX;
    return std::ranges::any_of(e.request.ins, [&](const Rdna2Inst& in) {
        return in.pc >= starts[block] && in.pc < hi && e.recognize.cfg_terminator(in) &&
               !in.is_end && in.opcode != 0x12 && branch_target(in) > e.plan.shape.end_pc;
    });
}

// Fills the successors of the groups the entry reaches. An edge that has no group is one that
// emit_case_exit refuses, except a branch past the end, which the switch form can follow.
SwitchReason connect_groups(const DispatchEmission& e, StructuredGroups& out) {
    const auto& groups = e.plan.groups;
    const auto exit = static_cast<uint32_t>(groups.blocks.size());
    out.successors.assign(exit + 1u, {});
    std::vector<bool> reached(exit, false);
    std::vector<uint32_t> pending{0};
    reached[0] = true;
    while (!pending.empty()) {
        const uint32_t group = pending.back();
        pending.pop_back();
        const uint32_t tail = groups.blocks[group].back();
        if (leaves_past_end(e, tail)) return SwitchReason::ExitPastEnd;
        auto& next = out.successors[group];
        for (const uint32_t block : e.plan.blocks.successors[tail]) {
            const uint32_t target = groups.dispatch_for_block[block];
            if (target >= exit || groups.blocks[target].front() != block) {
                out.form.detail = "an edge enters no group";
                return SwitchReason::Nesting;
            }
            next.push_back(target);
            if (reached[target]) continue;
            reached[target] = true;
            pending.push_back(target);
        }
        // Without the shared exit, a program with two ends would run on from one of them.
        if (next.empty()) next.push_back(exit);
    }
    return std::ranges::all_of(reached, std::identity{}) ? SwitchReason::None
                                                         : SwitchReason::DeadGroups;
}

class StructuredEmitter {
public:
    StructuredEmitter(DispatchEmission& e, CrossLaneServices& services,
                      ir::cfg::ServiceObservation& observation, const StructuredGroups& groups)
        : e_(e), services_(services), observation_(observation), successors_(groups.successors),
          structure_(groups.structure) {}

    bool emit() {
        auto& b = e_.b;
        bool falls = false;
        if (!e_.request.initial_active) return list(structure_.root, {}, falls) && falls;
        // Padded launch: a lane that never runs skips the region.
        const uint32_t merge = b.id(), body = b.id();
        const uint32_t active = b.load_function(b.t_bool, e_.vars.active);
        b.emit_selmerge(merge);
        b.emit_condbranch(active, body, merge);
        b.emit_label(body);
        if (!list(structure_.root, {}, falls) || !falls) return false;
        b.emit_branch(merge);
        b.emit_label(merge);
        return true;
    }

private:
    // The innermost loop around a list.
    struct Loop {
        uint32_t header = kNone, follow = kNone;   // groups
        uint32_t merge = 0, next = 0;   // labels

        // The label an edge to `target` leaves the list for, or 0 when it stays.
        uint32_t way_out(uint32_t target) const {
            if (!merge) return 0;
            return target == header ? next : target == follow ? merge : 0;
        }
    };

    // Each of these sets `falls` to whether control goes on in the block they leave open.
    bool list(uint32_t id, const Loop& loop, bool& falls) {
        falls = true;
        for (const auto& item : structure_.lists[id]) {
            if (!falls) return false;
            if (!(item.body == kNone ? block(item, loop, falls) : nested_loop(item, loop, falls)))
                return false;
        }
        return true;
    }

    bool nested_loop(const BlockStructure::Item& item, const Loop& outer, bool& falls) {
        auto& b = e_.b;
        const uint32_t header = b.id(), body = b.id();
        const Loop loop{item.block, item.follow, b.id(), b.id()};
        b.emit_branch(header);
        b.emit_label(header);
        b.emit_loopmerge(loop.merge, loop.next);
        b.emit_branch(body);
        b.emit_label(body);
        bool runs_off = false;
        if (!list(item.body, loop, runs_off) || runs_off) return false;
        b.emit_label(loop.next);
        b.emit_branch(header);
        b.emit_label(loop.merge);
        leave_or_fall(item.follow, outer, falls);
        return true;
    }

    void leave_or_fall(uint32_t target, const Loop& loop, bool& falls) {
        const uint32_t label = loop.way_out(target);
        falls = !label;
        if (label) e_.b.emit_branch(label);
    }

    bool block(const BlockStructure::Item& item, const Loop& loop, bool& falls) {
        const auto& next = successors_[item.block];
        falls = true;
        if (next.empty()) return true;   // the exit
        BlockEnd end;
        if (!emit_group(e_, services_, observation_, item.block, end)) return false;
        if (end.service && !e_.plan.shape.graphics) services_.emit_subgroup_phase(e_, end.kind);
        if (next.size() == 2) return selection(item, loop, falls);
        leave_or_fall(next.front(), loop, falls);
        return next.size() == 1;
    }

    // The group stored which of its two successors comes next.
    bool selection(const BlockStructure::Item& item, const Loop& loop, bool& falls) {
        auto& b = e_.b;
        const auto& next = successors_[item.block];
        const uint32_t taken =
            b.ucmp(Op_IEqual, b.load_function(b.t_u32, e_.vars.pc), b.uconst(next[0]));
        const uint32_t merge = b.id();
        std::array<uint32_t, 2> labels{};
        falls = false;
        for (size_t i = 0; i < labels.size(); ++i) {
            labels[i] = loop.way_out(next[i]);
            if (labels[i]) continue;
            labels[i] = item.arm[i] == kNone ? merge : b.id();
            falls |= labels[i] == merge;
        }
        b.emit_selmerge(merge);
        b.emit_condbranch(taken, labels[0], labels[1]);
        // In program order, as the cases of the switch form are, so that a program with two refused
        // groups is refused for the same one.
        const size_t first = next[0] < next[1] ? 0 : 1;
        for (const size_t i : {first, 1 - first}) {
            if (labels[i] == merge || loop.way_out(next[i])) continue;
            b.emit_label(labels[i]);
            bool arm_falls = false;
            if (!list(item.arm[i], loop, arm_falls)) return false;
            if (arm_falls) b.emit_branch(merge);
            falls |= arm_falls;
        }
        b.emit_label(merge);
        if (!falls) b.emit_unreachable();
        return true;
    }

    DispatchEmission& e_;
    CrossLaneServices& services_;
    ir::cfg::ServiceObservation& observation_;
    const std::vector<std::vector<uint32_t>>& successors_;
    const BlockStructure& structure_;
};

}   // namespace

StructuredGroups plan_structured_groups(const DispatchEmission& e, const TripBound& trip_bound) {
    StructuredGroups out;
    auto& form = out.form;
    form.entry_pc = e.request.ins.front().pc;
    form.graphics = e.plan.shape.graphics;
    form.groups = e.plan.groups.blocks.size();
    form.reason = keeps_switch(e.plan, trip_bound);
    if (form.structured()) form.reason = connect_groups(e, out);
    if (!form.structured()) return out;
    out.structure = ir::cfg::build_block_structure(out.successors);
    form.loops = out.structure.loops;
    form.ifs = out.structure.ifs;
    if (!out.structure.found()) {
        form.reason = SwitchReason::Nesting;
        form.detail = out.structure.reason;
    }
    return out;
}

bool emit_structured_groups(DispatchEmission& e, CrossLaneServices& services,
                            ir::cfg::ServiceObservation& observation,
                            const StructuredGroups& groups) {
    // The module says so itself, as an OpSwitch does for the other form.
    const std::string text = kStructuredDispatchMarker + std::to_string(groups.form.entry_pc);
    std::vector<uint32_t> marker;
    e.b.pstr(marker, text.c_str());
    SpirvCompute::putv(e.b.debug, Op_ModuleProcessed, marker);
    if (!StructuredEmitter(e, services, observation, groups).emit()) return false;
    observation.complete();
    return true;
}

}   // namespace prosper::gpu::dispatcher
