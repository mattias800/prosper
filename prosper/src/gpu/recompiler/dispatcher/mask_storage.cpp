// mask_storage.cpp -- which saved masks and spill lanes get a variable of their own, and where an
// ordinary VGPR write ends a spill lane's lifetime.
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu::dispatcher {
namespace {

void classify_lane_slots(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                         const RegState& initial, const DispatchRegisters& registers,
                         const DispatchFacts& facts, MaskStorage& storage) {
    // A lane spill can precede another static definition of its mask in a back-edge block, hence the
    // complete discovery pass above occurs before classifying any spill slots here.
    for (const auto& in : ins) {
        if (in.is_end) break;
        if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361 &&
            in.src[1].kind == OperandKind::InlineInt && in.src[1].value >= 0 &&
            in.src[1].value <= 63) {
            const std::pair<int, int> slot{in.dst.value, in.src[1].value};
            // A fragment Wave64 spill of a saved B64 mask consumes one physical ballot dword.
            // Persist it in the scalar-data lane domain; the Bool-slot representation cannot
            // distinguish LO from HI and would reload false at a later dispatcher case. Direct
            // architectural EXEC/VCC sources and other stages retain their mask-slot treatment.
            const bool fragment_physical_mask_word =
                b.is_fragment && b.wave_size == 64 && in.src[0].kind == OperandKind::SGPR &&
                (registers.static_mask_keys.count(in.src[0].value) ||
                 (in.src[0].value > 0 && registers.static_mask_keys.count(in.src[0].value - 1)));
            // A compute spill whose source the Wave64 analysis proves is scalar data AT THIS WRITE is
            // a data slot, even when the same physical SGPR holds a mask elsewhere in the program
            // (Kena 0x5008ec0000 spills s30 at pc451 and saves EXEC into s[30:31] at pc1246). The
            // static rule below would give it only a Bool variable and lose the value at the next
            // dispatcher block. Undecided sources keep the static rule.
            const bool proven_data_spill = b.is_compute &&
                                           facts.wave64.scalar_data_writelane_pcs.contains(in.pc) &&
                                           !b.wave64_mask_writelane_alias_pcs.contains(in.pc);
            // A write the slot-domain analysis proves stores a Bool is a mask slot, including a
            // re-spill of a reloaded mask whose SGPR is not otherwise a mask key (#4600).
            const bool is_mask =
                !fragment_physical_mask_word && !proven_data_spill &&
                (facts.wave64.mask_writelane_pcs.contains(in.pc) || in.src[0].value == 106 ||
                 in.src[0].value == 107 || in.src[0].value == 126 || in.src[0].value == 127 ||
                 (in.src[0].kind == OperandKind::SGPR &&
                  (registers.static_mask_keys.count(in.src[0].value) ||
                   b.wave64_mask_writelane_alias_pcs.contains(in.pc))));
            (is_mask ? storage.mask_lane_slots : storage.lane_slots).insert(slot);
        }
    }
    for (const auto& vg : initial.vgpr_lane_slots)
        for (const auto& slot : vg.second) storage.lane_slots.emplace(vg.first, slot.first);
    for (const auto& vg : initial.vgpr_lane_mask_slots)
        for (const auto& slot : vg.second) storage.mask_lane_slots.emplace(vg.first, slot.first);
}

// Map presence is the scalar-spill validity bit in RegState. Function variables cannot encode
// that compile-time type state: saving an erased slot as zero and reconstructing it in the next
// dispatcher case would turn an invalid lifetime into a valid scalar zero. Conservatively reject
// any CFG path on which an ordinary VGPR write can invalidate a spill array before v_readlane;
// a later v_writelane starts a fresh lifetime and clears the tombstone, matching emit_alu.
bool solve_lane_slot_invalidation(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                                  const RegState& initial, const DispatchPlan& plan,
                                  MaskStorage& storage) {
    const auto& shape = plan.shape;
    const auto& blocks = plan.blocks;
    const auto& registers = plan.registers;
    std::vector<std::set<int>> invalidated_in(blocks.starts.size());
    std::vector<bool> invalidated_reachable(blocks.starts.size(), false);
    invalidated_in.front().insert(initial.invalidated_vgpr_lane_slots.begin(),
                                  initial.invalidated_vgpr_lane_slots.end());
    invalidated_reachable.front() = true;
    std::vector<uint32_t> pending{0};
    while (!pending.empty()) {
        const uint32_t block = pending.back();
        pending.pop_back();
        std::set<int> invalidated = invalidated_in[block];
        const uint32_t lo = blocks.starts[block];
        const uint32_t hi =
            block + 1 < blocks.starts.size() ? blocks.starts[block + 1] : UINT32_MAX;
        for (const auto& in : ins) {
            if (in.pc < lo || in.pc >= hi || in.is_end) continue;
            if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361) {
                invalidated.erase(in.dst.value);
                continue;
            }
            if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360 &&
                invalidated.contains(in.src[0].value))
                return reject_cfg(b, in.pc, "invalidated-vgpr-lane-slot");
            for_each_possible_vector_write(in, registers.max_observable_vgpr, [&](int reg) {
                if (storage.spill_vgprs.contains(reg)) invalidated.insert(reg);
            });
            const int tfe_status = rdna2_tfe_status_vgpr(in);
            if (storage.spill_vgprs.contains(tfe_status)) invalidated.insert(tfe_status);
        }
        for (uint32_t successor : blocks.successors[block]) {
            if (!invalidated_reachable[successor]) {
                invalidated_reachable[successor] = true;
                invalidated_in[successor] = invalidated;
                pending.push_back(successor);
                continue;
            }
            const size_t before = invalidated_in[successor].size();
            invalidated_in[successor].insert(invalidated.begin(), invalidated.end());
            if (invalidated_in[successor].size() != before) pending.push_back(successor);
        }
    }
    if (const auto terminal = blocks.block_for_pc.find(shape.end_pc);
        terminal != blocks.block_for_pc.end() && invalidated_reachable[terminal->second])
        storage.terminal_invalidated_vgpr_lane_slots = {invalidated_in[terminal->second].begin(),
                                                        invalidated_in[terminal->second].end()};
    return true;
}

}   // namespace

bool plan_mask_storage(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                       const RegState& initial, DispatchPlan& plan) {
    const auto& blocks = plan.blocks;
    const auto& facts = plan.facts;
    auto& storage = plan.storage;
    storage.mask_keys = facts.wave64.spill_mask_keys;
    add_portable_mask_half_keys(b, storage.mask_keys);
    for (uint32_t block = 0; block < blocks.starts.size(); ++block)
        if (facts.wave64_mask_half_reachable[block])
            for (const auto& alias : facts.wave64_mask_half_sreg_in[block])
                storage.mask_half_alias_keys.insert(alias.first);
    classify_lane_slots(b, ins, initial, plan.registers, facts, storage);
    for (const auto& slot : storage.lane_slots) storage.spill_vgprs.insert(slot.first);
    for (const auto& slot : storage.mask_lane_slots) storage.spill_vgprs.insert(slot.first);
    storage.terminal_invalidated_vgpr_lane_slots = initial.invalidated_vgpr_lane_slots;
    return storage.spill_vgprs.empty() ||
           solve_lane_slot_invalidation(b, ins, initial, plan, storage);
}

}   // namespace prosper::gpu::dispatcher
