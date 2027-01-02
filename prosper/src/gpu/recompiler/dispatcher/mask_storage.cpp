// mask_storage.cpp -- which saved masks and spill lanes get a variable of their own, and where an
// ordinary VGPR write ends a spill lane's lifetime.
#include "gpu/recompiler/instructions_in.hpp"
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <climits>
#include <iterator>

namespace prosper::gpu::dispatcher {
namespace {

void classify_lane_slots(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                         const RegState& initial, const DispatchPlan& plan, MaskStorage& storage) {
    const auto& registers = plan.registers;
    // A lane spill can precede another static definition of its mask in a back-edge block, hence the
    // complete discovery pass occurs before classifying any spill slots here.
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
            // A compute or Wave32 pixel spill whose source is proved scalar data AT THIS WRITE is a
            // data slot, even when the same physical SGPR holds a mask elsewhere in the program
            // (Kena 0x5008ec0000 spills s30 at pc451 and saves EXEC into s[30:31] at pc1246). The
            // static rule below would give it only a Bool variable and lose the value at the next
            // dispatcher block. Undecided sources keep the static rule.
            const bool proven_data_spill =
                (b.is_compute || (b.is_fragment && b.wave_size == 32)) &&
                plan.validity.at_pc.scalar_data_writelane.contains(in.pc) &&
                !plan.tags.writelane_alias_pcs.contains(in.pc);
            // A write the slot-domain analysis proves stores a Bool is a mask slot, including a
            // re-spill of a reloaded mask whose SGPR is not otherwise a mask key (#4600).
            const bool is_mask =
                !fragment_physical_mask_word && !proven_data_spill && !mask_gives_words(b) &&
                (plan.tags.mask_writelane_pcs.contains(in.pc) || in.src[0].value == 106 ||
                 in.src[0].value == 107 || in.src[0].value == 126 || in.src[0].value == 127 ||
                 (in.src[0].kind == OperandKind::SGPR &&
                  (registers.static_mask_keys.count(in.src[0].value) ||
                   plan.tags.writelane_alias_pcs.contains(in.pc))));
            // A lane that keeps the mask itself (fragment_parked_mask_pcs) has no word to store.
            const bool parked = b.fragment_parked_mask_pcs.contains(in.pc);
            (is_mask || parked ? storage.mask_lane_slots : storage.lane_slots).insert(slot);
        }
    }
    for (const auto& vg : initial.vgpr_lane_slots)
        for (const auto& slot : vg.second) storage.lane_slots.emplace(vg.first, slot.first);
    for (const auto& vg : initial.vgpr_lane_mask_slots)
        for (const auto& slot : vg.second) storage.mask_lane_slots.emplace(vg.first, slot.first);
}

using Slot = std::pair<int, int>;   // (VGPR, lane)

std::set<Slot> all_slots(const MaskStorage& storage) {
    std::set<Slot> slots = storage.lane_slots;
    slots.insert(storage.mask_lane_slots.begin(), storage.mask_lane_slots.end());
    return slots;
}

void add_slots_of(std::set<Slot>& to, const std::set<Slot>& slots, int vgpr) {
    for (auto slot = slots.lower_bound({vgpr, INT_MIN}); slot != slots.end() && slot->first == vgpr;
         ++slot)
        to.insert(*slot);
}

// Which slots has a V_WRITELANE reached at a block's entry: on some path, and on every path?
struct ReachedSlots {
    std::set<Slot> some, every;
};

// CONFIDENCE: HIGH -- which pixels share a wave, and in which lanes, is the hardware's choice, so no
// program can know the word that one numbered lane has of an interpolated input. The same goes for
// every register a pixel wave starts with. Ninja Gaiden 4's materials spill to the register that held
// one, behind a test, and reload behind another.
bool leaves_unknowable_lanes(const SpirvCompute& b, const Rdna2Inst& in) {
    return b.is_fragment && in.fmt == Rdna2Format::VINTRP;
}

// A lane chosen at run time may be any slot of its VGPR and is certain to be none.
std::vector<ReachedSlots> slots_written_in(const std::vector<Rdna2Inst>& ins,
                                           const DispatchPlan& plan, const MaskStorage& storage) {
    const auto& starts = plan.blocks.starts;
    std::vector<ReachedSlots> writes(starts.size());
    const std::set<Slot> slots = all_slots(storage);
    for (const auto& in : ins) {
        if (in.is_end) break;
        const auto next = std::ranges::upper_bound(starts, in.pc);
        if (next == starts.begin()) continue;
        ReachedSlots& block = writes[static_cast<size_t>(next - starts.begin()) - 1];
        if (in.fmt != Rdna2Format::VOP3 || in.opcode != 0x361) continue;
        if (in.src[1].kind == OperandKind::InlineInt) {
            block.some.insert({in.dst.value, in.src[1].value});
            block.every.insert({in.dst.value, in.src[1].value});
            continue;
        }
        add_slots_of(block.some, slots, in.dst.value);
    }
    return writes;
}

std::vector<ReachedSlots> slots_reached(const std::vector<Rdna2Inst>& ins, const RegState& initial,
                                        const DispatchPlan& plan, const MaskStorage& storage) {
    const std::vector<ReachedSlots> writes = slots_written_in(ins, plan, storage);
    std::vector<ReachedSlots> reached(writes.size());
    std::vector<bool> seen(writes.size());
    for (const auto* slots : {&initial.vgpr_lane_slots, &initial.vgpr_lane_mask_slots})
        for (const auto& [vgpr, lanes] : *slots)
            for (const auto& lane : lanes) reached.front().some.emplace(vgpr, lane.first);
    reached.front().every = reached.front().some;
    seen.front() = true;
    std::vector<uint32_t> pending{0};
    while (!pending.empty()) {
        const uint32_t block = pending.back();
        pending.pop_back();
        ReachedSlots out = reached[block];
        out.some.insert(writes[block].some.begin(), writes[block].some.end());
        out.every.insert(writes[block].every.begin(), writes[block].every.end());
        for (const uint32_t successor : plan.blocks.successors[block]) {
            ReachedSlots& in = reached[successor];
            if (!seen[successor]) {
                seen[successor] = true;
                in = out;
                pending.push_back(successor);
                continue;
            }
            const size_t some = in.some.size(), every = in.every.size();
            in.some.insert(out.some.begin(), out.some.end());
            std::erase_if(in.every, [&](const auto& slot) { return !out.every.contains(slot); });
            if (in.some.size() != some || in.every.size() != every) pending.push_back(successor);
        }
    }
    return reached;
}

// Map presence is the scalar-spill validity bit in RegState. Function variables cannot encode
// that compile-time type state: saving an erased slot as zero and reconstructing it in the next
// dispatcher case would turn an invalid lifetime into a valid scalar zero. Conservatively reject
// any CFG path on which an ordinary VGPR write can invalidate a spill array before v_readlane;
// a later v_writelane starts a fresh lifetime of its own lane and clears that lane's tombstone.
bool solve_lane_slot_invalidation(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                                  const RegState& initial, const std::vector<ReachedSlots>& reached,
                                  const DispatchPlan& plan, MaskStorage& storage) {
    const auto& shape = plan.shape;
    const auto& blocks = plan.blocks;
    const auto& registers = plan.registers;
    const std::set<Slot> slots = all_slots(storage);
    const auto invalidate = [&](std::set<Slot>& ended, int vgpr) {
        add_slots_of(ended, slots, vgpr);
    };
    // A lane without a slot of its own, or one only the guest knows, reads as any of them.
    const auto reads_ended = [&](const std::set<Slot>& ended, const Rdna2Inst& read) {
        const Slot slot{read.src[0].value, read.src[1].value};
        if (read.src[1].kind == OperandKind::InlineInt && slots.contains(slot))
            return ended.contains(slot);
        const auto any = ended.lower_bound({slot.first, INT_MIN});
        return any != ended.end() && any->first == slot.first;
    };
    std::vector<std::set<Slot>> invalidated_in(blocks.starts.size());
    std::vector<bool> invalidated_reachable(blocks.starts.size(), false);
    for (const int vgpr : initial.invalidated_vgpr_lane_slots)
        invalidate(invalidated_in.front(), vgpr);
    invalidated_reachable.front() = true;
    std::vector<uint32_t> pending{0};
    while (!pending.empty()) {
        const uint32_t block = pending.back();
        pending.pop_back();
        std::set<Slot> invalidated = invalidated_in[block];
        std::set<Slot> filled = reached[block].some;
        const uint32_t lo = blocks.starts[block];
        const uint32_t hi =
            block + 1 < blocks.starts.size() ? blocks.starts[block + 1] : UINT32_MAX;
        for (const auto& in : instructions_in(ins, lo, hi)) {
            if (in.is_end) continue;
            if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361) {
                if (in.src[1].kind != OperandKind::InlineInt) {
                    add_slots_of(filled, slots, in.dst.value);
                    continue;
                }
                invalidated.erase({in.dst.value, in.src[1].value});
                filled.insert({in.dst.value, in.src[1].value});
                continue;
            }
            if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360 && reads_ended(invalidated, in))
                return reject_cfg(b, in.pc, "invalidated-vgpr-lane-slot");
            // Before the first spill there is no slot to end, only the word a reload would find.
            const std::set<Slot>& may_end = leaves_unknowable_lanes(b, in) ? filled : slots;
            for_each_possible_vector_write(in, registers.max_observable_vgpr, [&](int reg) {
                add_slots_of(invalidated, may_end, reg);
            });
            const int tfe_status = rdna2_tfe_status_vgpr(in);
            invalidate(invalidated, tfe_status);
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
        terminal != blocks.block_for_pc.end() && invalidated_reachable[terminal->second]) {
        storage.terminal_invalidated_vgpr_lane_slots.clear();
        for (const auto& [vgpr, lane] : invalidated_in[terminal->second])
            storage.terminal_invalidated_vgpr_lane_slots.insert(vgpr);
    }
    storage.ended_spills = std::move(invalidated_in);
    return true;
}

// A slot that no V_WRITELANE has reached is no slot yet. One that only some paths wrote is a lane of the
// vector on the others. Where that is a genuine word for the guest, the slot's variable lacks it.
void find_unwritten_slots(const std::vector<ReachedSlots>& reached, DispatchPlan& plan) {
    MaskStorage& storage = plan.storage;
    storage.unwritten_spills.assign(reached.size(), {});
    storage.partly_written_spills.assign(reached.size(), {});
    for (size_t block = 0; block < reached.size(); ++block) {
        for (const auto* slots : {&storage.lane_slots, &storage.mask_lane_slots})
            std::ranges::set_difference(*slots, reached[block].some,
                                        std::inserter(storage.unwritten_spills[block],
                                                      storage.unwritten_spills[block].end()));
        if (const EntryValidity* known = plan.validity.at(static_cast<uint32_t>(block)))
            for (const auto& slot : known->defined_slots)
                if (reached[block].some.contains(slot) && !reached[block].every.contains(slot))
                    storage.partly_written_spills[block].insert(slot);
    }
}

}   // namespace

bool plan_mask_storage(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                       const RegState& initial, DispatchPlan& plan) {
    const auto& blocks = plan.blocks;
    const auto& tags = plan.tags;
    auto& storage = plan.storage;
    storage.mask_keys = tags.spill_mask_keys;
    add_portable_mask_half_keys(b, storage.mask_keys);
    for (uint32_t block = 0; block < blocks.starts.size(); ++block)
        if (tags.mask_half_reachable[block])
            for (const auto& alias : tags.mask_half_sregs[block])
                storage.mask_half_alias_keys.insert(alias.first);
    classify_lane_slots(b, ins, initial, plan, storage);
    for (const auto& slot : storage.lane_slots) storage.spill_vgprs.insert(slot.first);
    for (const auto& slot : storage.mask_lane_slots) storage.spill_vgprs.insert(slot.first);
    storage.terminal_invalidated_vgpr_lane_slots = initial.invalidated_vgpr_lane_slots;
    if (storage.spill_vgprs.empty()) return true;
    const std::vector<ReachedSlots> reached = slots_reached(ins, initial, plan, storage);
    find_unwritten_slots(reached, plan);
    return solve_lane_slot_invalidation(b, ins, initial, reached, plan, storage);
}

}   // namespace prosper::gpu::dispatcher
