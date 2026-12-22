// dispatch_state.cpp -- moves the guest register file between Function variables and one case.
#include "gpu/recompiler/dispatcher/dispatch_emission.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/fragment_packet_mask_requirements.hpp"
#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_dpp_row_shr.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"

namespace prosper::gpu::dispatcher {

RegState load_state(DispatchEmission& e, uint32_t dispatch) {
    auto& b = e.b;
    const auto& vars = e.vars;
    const auto& request = e.request;
    const auto& groups = e.plan.groups;
    const auto& plan = e.plan;
    const auto& initial = e.initial;
    const auto& shape = e.plan.shape;
    const auto& blocks = e.plan.blocks;
    const auto& facts = e.plan.facts;
    const auto& ngg_ordinary_row_sources = b.ngg_ordinary_row_sources;
    const bool ngg_terminal_full_exec = b.ngg_full_exec_pcs.contains(shape.end_pc);
    RegState state;
    state.vector_native_interpolation = initial.vector_native_interpolation;
    state.vector_wave_size = initial.vector_wave_size;
    state.track_scc_definition = initial.track_scc_definition;
    state.scalar_presence_has_no_placeholders = false;
    state.max_vgpr = initial.max_vgpr;
    state.sreg_input = initial.sreg_input;
    state.smem_x16_descriptor_loads = initial.smem_x16_descriptor_loads;
    state.smem_x16_descriptor_analysis_done = initial.smem_x16_descriptor_analysis_done;
    state.smem_pointer_loads = initial.smem_pointer_loads;
    state.smem_raw_x2_data_loads = initial.smem_raw_x2_data_loads;
    state.smem_raw_immediate_wide_data_loads = initial.smem_raw_immediate_wide_data_loads;
    state.smem_raw_register_wide_data_loads = initial.smem_raw_register_wide_data_loads;
    state.smem_raw_offset_scalar_source_pcs = initial.smem_raw_offset_scalar_source_pcs;
    state.smem_raw_owned_wide_data_loads = initial.smem_raw_owned_wide_data_loads;
    state.smem_raw_nested_wide_data_loads = initial.smem_raw_nested_wide_data_loads;
    state.smem_owned_nested_wide_chains = initial.smem_owned_nested_wide_chains;
    state.smem_owned_raw_x2_chains = initial.smem_owned_raw_x2_chains;
    state.smem_raw_wide_data_loads = initial.smem_raw_wide_data_loads;
    state.smem_pointer_analysis_done = initial.smem_pointer_analysis_done;
    state.smem_x2_descriptor_fragment_loads = initial.smem_x2_descriptor_fragment_loads;
    state.smem_x2_descriptor_fragment_analysis_done =
        initial.smem_x2_descriptor_fragment_analysis_done;
    state.reads_scc = initial.reads_scc;
    state.native_saved_mask_words = uses_native_saved_mask_words(b);
    state.invalidated_vgpr_lane_slots = initial.invalidated_vgpr_lane_slots;
    for (const auto& kv : vars.vgprs) {
        if (dispatch != kTerminalState && !groups.vector_reads[dispatch].contains(kv.first))
            continue;
        state.vreg[kv.first] = b.load_function(b.t_u32, kv.second);
    }
    for (const auto& kv : vars.sgprs) state.sreg[kv.first] = b.load_function(b.t_u32, kv.second);
    const std::set<int>* entry_b32 = nullptr;
    const std::set<int>* entry_b64 = nullptr;
    const std::set<int>* entry_wave64_b64 = nullptr;
    const std::set<int>* entry_wave64_scalar_words = nullptr;
    const std::map<int, uint32_t>* entry_wave64_mask_halves = nullptr;
    uint32_t entry_block = UINT32_MAX;
    if (dispatch != kTerminalState)
        entry_block = groups.blocks[dispatch].front();
    else if (const auto terminal = blocks.block_for_pc.find(shape.end_pc);
             terminal != blocks.block_for_pc.end())
        entry_block = terminal->second;
    // #3133's token, narrowed to the saves that can actually REACH this block entry.
    //
    // The TERMINAL call (`dispatch == kTerminalState`) deliberately does not narrow. `end_pc` is
    // inserted into `start_set` by the service plan, so its block lookup always succeeds and a `block_for_pc`
    // fallback here would be dead code -- but the terminal case is not entered only from that
    // block's CFG predecessors: waves reach it through `s_trap` and `proven_exit_target` edges
    // this walk does not model. Use the whole-stream set there, which is #3133's behaviour and
    // covers every one of them.
    const bool narrow = dispatch != kTerminalState && entry_block != UINT32_MAX &&
                        plan.entry_m0.reachable[entry_block];
    const std::set<int>& entry_m0_here =
        narrow ? plan.entry_m0.in[entry_block] : plan.entry_m0.may_hold;
    // The Wave64 MUST scalar-word set is this MAY set's KILL (#4706): a word in it had a value-
    // publishing write after the last save on every path here (a save of a value-less M0 drops
    // the word from it), the same tag the filter below trusts for every reloaded scalar. Kena's
    // compute `0x5008dc0000` saves M0 into s14 at pc85, reuses s14 as a loop counter, and was
    // refused at pc491 without it.
    const std::set<int>* m0_kill_words = nullptr;
    if (narrow && (b.is_compute || b.is_fragment) && b.wave_size == 64 &&
        facts.wave64.reachable[entry_block])
        m0_kill_words = &facts.wave64.in[entry_block].scalar_words;
    for (int reg : entry_m0_here) {
        if (m0_kill_words && m0_kill_words->contains(reg)) continue;
        state.sreg.erase(reg);
        state.sreg_entry_m0.insert(reg);
    }
    if (b.allow_b32_masks) {
        if (entry_block != UINT32_MAX && facts.wave32_words.reachable[entry_block]) {
            entry_b32 = &facts.wave32_words.masks[entry_block];
            entry_b64 = &facts.wave32_words.pairs[entry_block];
        }
    }
    const bool filters_wave64_b64 = (b.is_compute || b.is_fragment) && b.wave_size == 64;
    if (filters_wave64_b64 && entry_block != UINT32_MAX && facts.wave64.reachable[entry_block]) {
        entry_wave64_b64 = &facts.wave64.in[entry_block].masks;
        entry_wave64_scalar_words = &facts.wave64.in[entry_block].scalar_words;
    }
    if (entry_block != UINT32_MAX && facts.wave64_mask_half_reachable[entry_block])
        entry_wave64_mask_halves = &facts.wave64_mask_half_sreg_in[entry_block];
    for (const auto& kv : vars.masks) {
        if (b.allow_b32_masks && (!entry_b64 || !entry_b64->contains(kv.first)) &&
            (!entry_b32 || !entry_b32->contains(kv.first)))
            continue;
        if (filters_wave64_b64 && (!entry_wave64_b64 || !entry_wave64_b64->contains(kv.first)) &&
            !(entry_block != UINT32_MAX &&
              portable_mask_half_at_entry(b, blocks.starts[entry_block], kv.first)))
            continue;
        state.sreg_bool[kv.first] = b.load_function(b.t_bool, kv.second);
        state.sreg_bool_narrowed[kv.first] = true;
    }
    if (entry_block != UINT32_MAX)
        load_portable_mask_half_types(b, state, blocks.starts[entry_block]);
    if (entry_wave64_mask_halves)
        for (const auto& kv : vars.mask_halves)
            if (const auto half = entry_wave64_mask_halves->find(kv.first);
                half != entry_wave64_mask_halves->end()) {
                state.sreg_wave64_mask_half[kv.first] = b.load_function(b.t_bool, kv.second);
                state.sreg_wave64_mask_half_index[kv.first] = half->second;
            }
    for (const auto& low : state.sreg_wave64_mask_half) {
        const int base = low.first;
        if (base & 1) continue;
        const auto high = state.sreg_wave64_mask_half.find(base + 1);
        const auto low_index = state.sreg_wave64_mask_half_index.find(base);
        const auto high_index = state.sreg_wave64_mask_half_index.find(base + 1);
        if (high == state.sreg_wave64_mask_half.end() ||
            low_index == state.sreg_wave64_mask_half_index.end() ||
            high_index == state.sreg_wave64_mask_half_index.end() || low_index->second != 0 ||
            high_index->second != 1)
            continue;
        const uint32_t lane = b.ibin(Op_BitwiseAnd, b.guest_lane_id(), b.uconst(63));
        state.sreg_bool[base] =
            b.bsel(b.ucmp(Op_UGreaterThanEqual, lane, b.uconst(32)), high->second, low.second);
        state.sreg_bool_narrowed[base] = true;
    }
    // A slot persisted in both domains holds only a placeholder in the one it did not last
    // receive on every path here. Load just the live one, so emit_alu reloads the domain the
    // CFG analysis typed (#4600); an untyped slot keeps both views.
    const SpillSlotDomains* entry_slots =
        dispatch != kTerminalState && b.is_compute && entry_wave64_b64
            ? &facts.wave64.in[entry_block].slot_domains
            : nullptr;
    auto slot_holds = [&](const std::pair<int, int>& slot, bool mask) {
        if (!entry_slots) return false;
        const auto found = entry_slots->find(slot);
        return found != entry_slots->end() &&
               (mask ? is_mask_domain(found->second) : found->second == SpillSlotDomain::Data);
    };
    // A slot never written on some path reloads the prologue's zero: mark every reloaded slot
    // (#4706) except one written on EVERY path from a defined word (defined_slots, #4714).
    const SpilledMaskHalves& halves_in = facts.wave64.in[entry_block % blocks.starts.size()].halves;
    if (b.wave_size == 32 && (b.is_compute || b.is_fragment))
        restore_wave32_dispatch_words(facts.wave32_words, entry_block, state);
    if (entry_wave64_b64) mark_relayed_words(halves_in, state);   // and relayed SGPRs, #4749
    for (const auto& kv : vars.lane_words)
        if (!(vars.lane_masks.contains(kv.first) && slot_holds(kv.first, /*mask*/ true))) {
            state.vgpr_lane_slots[kv.first.first][kv.first.second] =
                b.load_function(b.t_u32, kv.second);
            const bool wave32_slot =
                b.wave_size == 32 && entry_block < facts.wave32_words.marks.size() &&
                facts.wave32_words.reachable[entry_block] &&
                facts.wave32_words.marks[entry_block].defined_slots.contains(kv.first);
            if (!(wave32_slot || (entry_wave64_b64 && halves_in.defined_slots.contains(kv.first))))
                state.lane_slot_merge_placeholder.insert(kv.first);
        }
    for (const auto& kv : vars.lane_masks)
        if (!(vars.lane_words.contains(kv.first) && slot_holds(kv.first, /*mask*/ false)))
            state.vgpr_lane_mask_slots[kv.first.first][kv.first.second] =
                b.load_function(b.t_bool, kv.second);
    const bool filters_wave64_scalar_scc = (b.is_compute || b.is_fragment) && b.wave_size == 64;
    const bool live_scalar_scc =
        !filters_wave64_scalar_scc ||
        (entry_block != UINT32_MAX && entry_block < facts.wave64.in.size() &&
         facts.wave64.in[entry_block].scalar_scc);
    state.scc = live_scalar_scc ? b.load_function(b.t_bool, vars.scc) : 0;
    const bool live_vcc = filters_wave64_b64 ? entry_wave64_b64 && entry_wave64_b64->contains(106)
                                             : (!entry_b32 || entry_b32->contains(106));
    state.vcc = live_vcc ? b.load_function(b.t_bool, vars.vcc) : 0;
    const bool live_exec =
        !request.packet_masks || initial.exec ||
        (entry_block != UINT32_MAX &&
         request.packet_masks->defined_before(blocks.starts[entry_block], kPacketInitialExec));
    state.exec = live_exec ? b.load_function(b.t_bool, vars.exec) : 0;
    // `sv` has a Function variable for every statically observed scalar lifetime, including
    // zero placeholders stored while the same physical pair carries only a Bool-domain mask.
    // Do not let those placeholders shadow the live mask after a dispatcher reload. A genuinely
    // dual-domain value (an inline/native-ballot S_MOV or scalar CSELECT-to-VCC) retains exact
    // scalar-word MUST facts and therefore keeps its scalar loads.
    if (entry_wave64_b64) {
        for (int base : *entry_wave64_b64) {
            for (int word = base; word < base + 2; ++word) {
                if (entry_wave64_scalar_words && entry_wave64_scalar_words->contains(word))
                    continue;
                state.sreg.erase(word);
                state.sreg_input.erase(word);
            }
        }
    }
    // Every referenced scalar has a Function variable, initialized to zero even when the
    // architectural word has no value on this path. The Wave64 MUST analysis is its separate
    // validity tag: remove all absent ordinary/special scalar words before emitting a case so
    // an uninitialized M0/SGPR cannot become a valid zero merely by crossing the dispatcher.
    if (entry_wave64_scalar_words) {
        for (int root : b.native_logical_word_roots)
            for (int word : {root, root + 1})
                if (!entry_wave64_scalar_words->contains(word))
                    state.unavailable_saved_mask_words.insert(word);
        if (entry_block != UINT32_MAX)
            load_missing_saved_mask_words(state, facts.wave64.in[entry_block].ambiguous,
                                          *entry_wave64_scalar_words);
        for (auto it = state.sreg.begin(); it != state.sreg.end();) {
            if (it->first <= 124 && !entry_wave64_scalar_words->contains(it->first))
                it = state.sreg.erase(it);
            else
                ++it;
        }
        for (auto it = state.sreg_input.begin(); it != state.sreg_input.end();) {
            if (it->first <= 124 && !entry_wave64_scalar_words->contains(it->first))
                it = state.sreg_input.erase(it);
            else
                ++it;
        }
        if (dispatch == kTerminalState)
            for (int word : *entry_wave64_scalar_words)
                if (state.sreg.contains(word) && !sreg_word_may_be_fabricated(state, word))
                    state.terminal_wave64_scalar_words.insert(word);
    } else if (filters_wave64_b64) {
        // An entry block the MUST walk never reached (only edges it does not model lead there:
        // s_trap, proven_exit_target) gets no filtering above, so no reloaded word is proven.
        // Mark them all, and SCC, so the fragment projection refuses in such a case (#4725).
        for (const auto* words : {&state.sreg, &state.sreg_input})
            for (const auto& kv : *words)
                if (kv.first <= 124) state.sreg_merge_placeholder.insert(kv.first);
        state.scc_merge_placeholder = true;
    }
    if (entry_b32) {
        for (int reg : *entry_b32) {
            state.sreg.erase(reg);
            state.sreg_input.erase(reg);
            state.sreg_bool_b32.insert(reg);
            if (reg == 106) {
                state.sreg_bool[106] = state.vcc;
                state.sreg_bool_narrowed[106] = true;
            }
        }
    }
    state.exec_narrowed = true;   // state-machine joins may carry a narrowed EXEC edge
    if (facts.wave64.track_active_vectors && dispatch != kTerminalState && entry_wave64_b64)
        restore_active_vector_words(halves_in.active_vectors.current, state);
    if (facts.wave32_words.tracks_active_data && dispatch != kTerminalState &&
        entry_block < facts.wave32_words.reachable.size() &&
        facts.wave32_words.reachable[entry_block])
        restore_active_vector_words(facts.wave32_words.active_data[entry_block].current, state);
    state.mubuf_pcrel_tables = initial.mubuf_pcrel_tables;
    state.smem_pcrel_tables = initial.smem_pcrel_tables;
    state.mtbuf_pcrel_tables = initial.mtbuf_pcrel_tables;
    if (b.ngg_workgroup_shell)
        restore_ngg_row_source_state(b, state, ngg_ordinary_row_sources, blocks.starts,
                                     groups.blocks, dispatch, shape.end_pc, ngg_terminal_full_exec);
    return state;
}

void save_state(DispatchEmission& e, const RegState& state, uint32_t dispatch) {
    auto& b = e.b;
    const auto& vars = e.vars;
    const auto& request = e.request;
    const auto& groups = e.plan.groups;
    // A dispatcher case starts from the persistent register file, executes exactly one guest
    // basic block, then returns to the common loop.  Only registers WRITTEN by that block need
    // to be copied back.  Saving every tracked VGPR/SGPR at every edge generated thousands of
    // redundant Function-memory stores for large kernels (Astro Bot's title compute shader has
    // around one hundred tracked registers and dozens of cases), creating severe register
    // pressure and scratch traffic in the host driver.  The conservative static writer sets
    // include multi-register loads and secondary scalar destinations; unchanged variables keep
    // the value loaded at the preceding dispatcher edge.
    for (const auto& kv : vars.vgprs) {
        if (!groups.vector_writes[dispatch].contains(kv.first)) continue;
        auto it = state.vreg.find(kv.first);
        b.store_function(kv.second, it == state.vreg.end() ? e.zero : it->second);
    }
    for (const auto& kv : vars.sgprs) {
        if (!groups.scalar_writes[dispatch].contains(kv.first)) continue;
        auto it = state.sreg.find(kv.first);
        b.store_function(kv.second, it == state.sreg.end() ? e.zero : it->second);
    }
    for (const auto& kv : vars.masks) {
        if (!groups.scalar_writes[dispatch].contains(kv.first)) continue;
        auto it = state.sreg_bool.find(kv.first);
        b.store_function(kv.second, it == state.sreg_bool.end() ? e.no : it->second);
    }
    for (const auto& kv : vars.mask_halves) {
        if (!groups.scalar_writes[dispatch].contains(kv.first)) continue;
        auto it = state.sreg_wave64_mask_half.find(kv.first);
        b.store_function(kv.second, it == state.sreg_wave64_mask_half.end() ? e.no : it->second);
    }
    for (const auto& kv : vars.lane_words) {
        uint32_t value = e.zero;
        auto vg = state.vgpr_lane_slots.find(kv.first.first);
        if (vg != state.vgpr_lane_slots.end()) {
            auto slot = vg->second.find(kv.first.second);
            if (slot != vg->second.end()) value = slot->second;
        }
        b.store_function(kv.second, value);
    }
    for (const auto& kv : vars.lane_masks) {
        uint32_t value = e.no;
        auto vg = state.vgpr_lane_mask_slots.find(kv.first.first);
        if (vg != state.vgpr_lane_mask_slots.end()) {
            auto slot = vg->second.find(kv.first.second);
            if (slot != vg->second.end()) value = slot->second;
        }
        b.store_function(kv.second, value);
    }
    // A poisoned (0) SCC degrades to bfalse at the block boundary: the same-block consumers
    // reject on the sentinel; cross-block staleness matches the pre-poison model.
    b.store_function(vars.scc, state.scc ? state.scc : b.bfalse());
    b.store_function(vars.vcc, state.vcc ? state.vcc : e.no);
    if (!request.packet_masks || state.exec) b.store_function(vars.exec, state.exec);
}

}   // namespace prosper::gpu::dispatcher
