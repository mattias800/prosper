// register_variables.cpp -- declares and initializes the persisted register file.
#include "gpu/recompiler/dispatcher/dispatch_emission.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/fragment_packet_mask_requirements.hpp"
#include "gpu/recompiler/rdna2_entry_vcc.hpp"

#include <cstdio>

namespace prosper::gpu::dispatcher {

void RegisterVariables::declare(DispatchEmission& e) {
    const auto& registers = e.plan.registers;
    const auto& storage = e.plan.storage;
    for (int r : registers.vregs) vgprs[r] = e.word_var();
    for (int r : registers.sregs) sgprs[r] = e.word_var();
    for (int r : storage.mask_keys) masks[r] = e.bool_var();
    for (int r : storage.mask_half_alias_keys) mask_halves[r] = e.bool_var();
    for (const auto& slot : storage.lane_slots) lane_words[slot] = e.word_var();
    for (const auto& slot : storage.mask_lane_slots) lane_masks[slot] = e.bool_var();
    for (const uint32_t offset : e.plan.addtid_slots.offsets) addtid_words[offset] = e.word_var();
    scc = e.bool_var();
    vcc = e.bool_var();
    exec = e.bool_var();
    pc = e.word_var();
    active = e.bool_var();
    if (e.plan.shape.has_guest_barrier) parked = e.bool_var();
}

bool RegisterVariables::initialize(DispatchEmission& e) {
    auto& b = e.b;
    const auto& initial = e.initial;
    const auto& request = e.request;
    const auto& ins = request.ins;
    const auto& shape = e.plan.shape;
    const auto& blocks = e.plan.blocks;
    for (const auto& kv : vgprs) {
        auto it = initial.vreg.find(kv.first);
        b.store_function(kv.second, it == initial.vreg.end() ? e.zero : it->second);
    }
    for (const auto& [reg, variable] : sgprs)
        b.store_function(variable, scalar_word_lost(initial, reg) ? lost_scalar_marker(b, reg)
                                                                  : sreg_seed(b, initial, reg));
    for (const auto& kv : masks) {
        auto it = initial.sreg_bool.find(kv.first);
        b.store_function(kv.second, it == initial.sreg_bool.end() ? e.no : it->second);
    }
    for (const auto& kv : mask_halves) b.store_function(kv.second, e.no);
    for (const auto& kv : lane_words) {
        uint32_t value = e.zero;
        auto vg = initial.vgpr_lane_slots.find(kv.first.first);
        if (vg != initial.vgpr_lane_slots.end()) {
            auto slot = vg->second.find(kv.first.second);
            if (slot != vg->second.end()) value = slot->second;
        }
        b.store_function(kv.second, value);
    }
    for (const auto& kv : lane_masks) {
        uint32_t value = e.no;
        auto vg = initial.vgpr_lane_mask_slots.find(kv.first.first);
        if (vg != initial.vgpr_lane_mask_slots.end()) {
            auto slot = vg->second.find(kv.first.second);
            if (slot != vg->second.end()) value = slot->second;
        }
        b.store_function(kv.second, value);
    }
    for (const auto& kv : addtid_words) b.store_function(kv.second, e.zero);
    b.store_function(scc, initial.scc ? initial.scc : lost_scc_marker(b));
    // The dispatcher has no runtime type tag for a physical VCC word recycled as scalar data.
    // Wave32's compile-time mask-domain analysis proves whether each implicit VCC consumer
    // sees a real mask. It is therefore safe to persist false while that lifetime is absent/dead;
    // load_state keeps the placeholder out of RegState on those entries. Other modes retain the
    // old fail-visible contract because they have no equivalent proof.
    // #3231: the entry value can also be provably DEAD. Astro Bot's world-map lighting consumer
    // `0x500571000` recycles the physical VCC words as scalar data before its final barrier phase,
    // then re-defines the pair with `v_cmp_le_u32 vcc, s12, v24` at the top of that phase's entry
    // block — pc 322, ahead of the block's first VCC read at 323 and its terminator at 325. Nothing
    // can observe what the dispatcher stored, so the old blanket refusal cost the title a
    // full-screen lighting pass for no correctness gain.
    //
    // Restricted to Wave64 COMPUTE, which is where the evidence is and where a second, independent
    // mechanism already stands behind this one: `load_state` only loads `vars.vcc` into `state.vcc`
    // for a block whose `BlockTags::mask_pairs` contains 106, and that set seeds 106 only
    // `if (initial.vcc)`. An absent entry VCC therefore reaches a consumer as *no value* (a
    // fail-visible reject) rather than as a fabricated `false`. Fragment Wave64 has the same
    // backstop but no live case, and every other stage has neither, so all of them keep the old
    // contract. A partial-workgroup extent is excluded as well: its padded invocations never
    // dispatch block 0, so they would keep the placeholder instead of the caller's value.
    const auto entry_data = [&](int word) {
        return initial.terminal_wave64_scalar_words.contains(word) && initial.sreg.contains(word);
    };
    const auto data_words =
        static_cast<uint8_t>((entry_data(106) ? 1u : 0u) | (entry_data(107) ? 2u : 0u));
    const bool entry_vcc_dead =
        !initial.vcc && !shape.proven_wave32_masks && b.is_compute && b.wave_size == 64 &&
        !request.initial_active &&
        (entry_block_defines_vcc_before_any_read(ins, blocks.starts.front(),
                                                 blocks.starts.size() > 1 ? blocks.starts[1]
                                                                          : UINT32_MAX) ||
         region_defines_vcc_before_any_read(ins, data_words) ||
         (request.packet_masks && !(request.packet_masks->demanded & kPacketInitialVcc)));
    if (!initial.vcc && !shape.proven_wave32_masks && !entry_vcc_dead) {
        if (diagnostics_enabled())
            std::fprintf(stderr,
                         "[missing-entry-vcc] pc=%u scalar-lo=%d scalar-hi=%d "
                         "input-lo=%d input-hi=%d bool-lo=%d bool-hi=%d "
                         "active=%d terminal-scalar-hi=%d\n",
                         ins.front().pc, initial.sreg.contains(106), initial.sreg.contains(107),
                         initial.sreg_input.contains(106), initial.sreg_input.contains(107),
                         initial.sreg_bool.contains(106), initial.sreg_bool.contains(107),
                         request.initial_active != 0,
                         initial.terminal_wave64_scalar_words.contains(107));
        return reject_cfg(b, ins.front().pc, "missing-entry-vcc");
    }
    b.store_function(vcc, initial.vcc ? initial.vcc : e.no);
    // A missing initial EXEC may be unused until a genuine original writer. The internal slot
    // still needs a valid SPIR-V initializer; load_state NEVER grants this placeholder authority.
    b.store_function(exec, request.packet_masks && !initial.exec ? e.no : initial.exec);
    b.store_function(pc, b.uconst(0));
    b.store_function(active, request.initial_active ? request.initial_active : e.yes);
    if (parked) b.store_function(parked, e.no);
    return true;
}

}   // namespace prosper::gpu::dispatcher
