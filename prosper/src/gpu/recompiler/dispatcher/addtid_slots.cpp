// addtid_slots.cpp -- which ADDTID spill slots of a pixel shader outlive the case that spills them.
#include "gpu/recompiler/instructions_in.hpp"
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/rdna2_active_vector_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <map>

namespace prosper::gpu::dispatcher {
namespace {

struct SlotAccess {
    uint32_t dispatch = 0;
    uint32_t pc = 0;
    bool spill = false;
    bool spilled_before = false;   // earlier in the same run of the case
};

// Every spill and reload by slot offset, in the order the cases emit them.
std::map<uint32_t, std::vector<SlotAccess>> find_accesses(const std::vector<Rdna2Inst>& ins,
                                                          const DispatchPlan& plan) {
    std::map<uint32_t, std::vector<SlotAccess>> accesses;
    const auto& starts = plan.blocks.starts;
    for (uint32_t dispatch = 0; dispatch < plan.groups.blocks.size(); ++dispatch) {
        std::set<uint32_t> spilled;
        for (const uint32_t block : plan.groups.blocks[dispatch]) {
            const uint32_t end = block + 1 < starts.size() ? starts[block + 1] : UINT32_MAX;
            for (const auto& in : instructions_in(ins, starts[block], end)) {
                if (addtid_spill_word(in) < 0) continue;
                const bool spill = in.opcode == kDsOpcodeWriteAddtidB32;
                accesses[in.literal].push_back(
                    {dispatch, in.pc, spill, spilled.contains(in.literal)});
                if (spill) spilled.insert(in.literal);
            }
        }
    }
    return accesses;
}

// Whether some reload can meet a word that another run of a case spilled.
bool crosses_cases(const std::vector<SlotAccess>& accesses) {
    return std::ranges::any_of(accesses, [&](const SlotAccess& reload) {
        return !reload.spill && std::ranges::any_of(accesses, [&](const SlotAccess& spill) {
            return spill.spill && (spill.dispatch != reload.dispatch || !reload.spilled_before);
        });
    });
}

}   // namespace

AddtidSlots plan_addtid_slots(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                              const DispatchPlan& plan) {
    AddtidSlots slots;
    if (!b.is_fragment || b.wave_size != 64) return slots;
    slots.used.resize(plan.groups.blocks.size());
    slots.spilled.resize(plan.groups.blocks.size());
    for (const auto& [offset, accesses] : find_accesses(ins, plan)) {
        // A case that runs again meets the words of its own last run, too.
        if (!crosses_cases(accesses) && !b.looped_addtid_offsets.contains(offset)) continue;
        slots.offsets.insert(offset);
        for (const auto& access : accesses) {
            slots.used[access.dispatch].insert(offset);
            if (access.spill) slots.spilled[access.dispatch].insert(offset);
            if (!access.spill && !access.spilled_before &&
                !plan.validity.at_pc.addtid_reload.contains(access.pc))
                slots.unproven_reloads.insert(access.pc);
        }
    }
    return slots;
}

}   // namespace prosper::gpu::dispatcher
