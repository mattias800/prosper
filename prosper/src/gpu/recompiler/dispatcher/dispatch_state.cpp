// dispatch_state.cpp -- moves the guest register file between Function variables and one case.
#include "gpu/recompiler/dispatcher/dispatch_emission.hpp"
#include "gpu/recompiler/rdna2_active_vector_words.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/fragment_packet_mask_requirements.hpp"
#include "gpu/recompiler/rdna2_guest_word_validity.hpp"
#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_dpp_row_shr.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"
#include "gpu/recompiler/rdna2_scalar_exec_scopes.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <utility>

namespace prosper::gpu::dispatcher {
namespace {

// What RegState keys an ADDTID slot by: the program's constant where there is one, whatever M0 holds
// here, or else M0's value. 0: M0 has none.
uint32_t addtid_slot_base(DispatchEmission& e, const RegState& state) {
    if (e.plan.validity.addtid_m0) return e.b.uconst(*e.plan.validity.addtid_m0);
    const auto m0 = state.sreg.find(124);
    return m0 == state.sreg.end() ? 0 : m0->second;
}
// Builds the register file one case starts from. The steps run in one fixed order: the loads are the
// byte contract, and later steps withdraw what earlier ones loaded.
class CaseReload {
public:
    CaseReload(DispatchEmission& emission, uint32_t dispatch);
    RegState run();

private:
    void copy_region_analyses();
    void load_registers();
    void note_zero_seeds();
    void withdraw_entry_m0();
    void load_masks();
    void join_mask_halves();
    void load_lane_slots();
    void load_flags();
    void load_addtid_slots();
    void withdraw_mask_placeholders();
    void withdraw_absent_scalars();
    void mark_all_scalars_unproven();
    void enter_wave32_masks();
    void restore_active_words();

    bool slot_holds(const std::pair<int, int>& slot, bool mask) const;
    void mark_missing_wave32_words();
    bool holds_mask(int reg) const {
        return tags_ && (tags_->mask_pairs.contains(reg) || tags_->mask_words.contains(reg));
    }

    DispatchEmission& e;
    SpirvCompute& b;
    const uint32_t dispatch_;
    const bool filters_wave64_;
    uint32_t block_ = UINT32_MAX;   // where the case starts; UINT32_MAX when no block does
    // Null where they do not apply or their solver never reached the block.
    const BlockTags* tags_ = nullptr;
    const EntryValidity* known_ = nullptr;
    const std::map<int, uint32_t>* mask_halves_ = nullptr;
    RegState state;
};

CaseReload::CaseReload(DispatchEmission& emission, uint32_t dispatch)
    : e(emission), b(emission.b), dispatch_(dispatch),
      filters_wave64_((b.is_compute || b.is_fragment) && b.wave_size == 64) {
    const auto& block_for_pc = e.plan.blocks.block_for_pc;
    if (dispatch_ != kTerminalState)
        block_ = e.plan.groups.blocks[dispatch_].front();
    else if (const auto terminal = block_for_pc.find(e.plan.shape.end_pc);
             terminal != block_for_pc.end())
        block_ = terminal->second;
    if (block_ == UINT32_MAX) return;
    const DispatchTags& tags = e.plan.tags;
    tags_ = tags.at(block_);
    known_ = e.plan.validity.at(block_);
    if (tags.mask_half_reachable[block_]) mask_halves_ = &tags.mask_half_sregs[block_];
}

void CaseReload::copy_region_analyses() {
    state.vector_native_interpolation = e.initial.vector_native_interpolation;
    state.vector_wave_size = e.initial.vector_wave_size;
    state.track_scc_definition = e.initial.track_scc_definition;
    state.scalar_presence_has_no_placeholders = false;
    state.max_vgpr = e.initial.max_vgpr;
    state.sreg_input = e.initial.sreg_input;
    state.smem_x16_descriptor_loads = e.initial.smem_x16_descriptor_loads;
    state.smem_x16_descriptor_analysis_done = e.initial.smem_x16_descriptor_analysis_done;
    state.smem_pointer_loads = e.initial.smem_pointer_loads;
    state.smem_launch_bases = e.initial.smem_launch_bases;
    state.smem_raw_x2_data_loads = e.initial.smem_raw_x2_data_loads;
    state.smem_raw_immediate_wide_data_loads = e.initial.smem_raw_immediate_wide_data_loads;
    state.smem_raw_register_wide_data_loads = e.initial.smem_raw_register_wide_data_loads;
    state.smem_raw_offset_scalar_source_pcs = e.initial.smem_raw_offset_scalar_source_pcs;
    state.smem_raw_owned_wide_data_loads = e.initial.smem_raw_owned_wide_data_loads;
    state.smem_raw_nested_wide_data_loads = e.initial.smem_raw_nested_wide_data_loads;
    state.smem_raw_wide_data_loads = e.initial.smem_raw_wide_data_loads;
    state.smem_pointer_analysis_done = e.initial.smem_pointer_analysis_done;
    state.smem_x2_descriptor_fragment_loads = e.initial.smem_x2_descriptor_fragment_loads;
    state.smem_x2_descriptor_fragment_analysis_done =
        e.initial.smem_x2_descriptor_fragment_analysis_done;
    state.loads_by_address = e.initial.loads_by_address;
    state.reads_scc = e.initial.reads_scc;
    state.native_saved_mask_words = uses_native_saved_mask_words(b);
    state.invalidated_vgpr_lane_slots = e.initial.invalidated_vgpr_lane_slots;
    state.mubuf_pcrel_tables = e.initial.mubuf_pcrel_tables;
    state.smem_pcrel_tables = e.initial.smem_pcrel_tables;
    state.mtbuf_pcrel_tables = e.initial.mtbuf_pcrel_tables;
    state.pcrel_address_pcs = e.initial.pcrel_address_pcs;
    state.chosen_buffer_reads = b.chosen_buffer_reads;
}

void CaseReload::load_registers() {
    for (const auto& kv : e.vars.vgprs) {
        if (dispatch_ != kTerminalState &&
            !e.plan.groups.vector_reads[dispatch_].contains(kv.first))
            continue;
        state.vreg[kv.first] = b.load_function(b.t_u32, kv.second);
    }
    for (const auto& kv : e.vars.sgprs) state.sreg[kv.first] = b.load_function(b.t_u32, kv.second);
}

// A word the region was entered without and nothing has written yet is still the zero its variable
// was initialized with. The emitter reports the reads of these loads; it emits them all the same.
void CaseReload::note_zero_seeds() {
    if (block_ == UINT32_MAX) return;
    const auto supplied = [&](const auto& words, int reg) {
        const auto value = words.find(reg);
        return value != words.end() && !b.zero_seeded_values.contains(value->second);
    };
    for (const auto& [reg, value] : state.vreg)
        if (!e.written.vgpr(block_, reg) && !supplied(e.initial.vreg, reg))
            b.zero_seeded_values.insert(value);
    for (const auto& [reg, value] : state.sreg)
        if (!e.written.sgpr(block_, reg) && !supplied(e.initial.sreg, reg) &&
            !e.initial.sreg_input.contains(reg))
            b.zero_seeded_values.insert(value);
}

void CaseReload::withdraw_entry_m0() {
    // #3133's token, narrowed to the saves that can actually REACH this block entry.
    //
    // The TERMINAL call (`dispatch_ == kTerminalState`) deliberately does not narrow. `end_pc` is
    // a block of its own in the guest CFG, so its block lookup always succeeds and a `block_for_pc`
    // fallback here would be dead code -- but the terminal case is not entered only from that
    // block's CFG predecessors: waves reach it through `s_trap` and `proven_exit_target` edges
    // this walk does not model. Use the whole-stream set there, which is #3133's behaviour and
    // covers every one of them.
    const bool narrow =
        dispatch_ != kTerminalState && block_ != UINT32_MAX && e.plan.entry_m0.reachable[block_];
    const std::set<int>& entry_m0_here =
        narrow ? e.plan.entry_m0.in[block_] : e.plan.entry_m0.may_hold;
    // The Wave64 MUST scalar-word set is this MAY set's KILL (#4706): a word in it had a value-
    // publishing write after the last save on every path here (a save of a value-less M0 drops
    // the word from it), the same tag the filter below trusts for every reloaded scalar. Kena's
    // compute `0x5008dc0000` saves M0 into s14 at pc85, reuses s14 as a loop counter, and was
    // refused at pc491 without it.
    const std::set<int>* m0_kill_words = nullptr;
    if (narrow && filters_wave64_ && tags_) m0_kill_words = &tags_->scalar_words;
    for (int reg : entry_m0_here) {
        if (m0_kill_words && m0_kill_words->contains(reg)) continue;
        state.sreg.erase(reg);
        state.sreg_entry_m0.insert(reg);
    }
}

void CaseReload::load_masks() {
    for (const auto& kv : e.vars.masks) {
        if ((b.allow_b32_masks || filters_wave64_) && !holds_mask(kv.first) &&
            !(filters_wave64_ && block_ != UINT32_MAX &&
              portable_mask_half_at_entry(b, e.plan.blocks.starts[block_], kv.first)))
            continue;
        state.sreg_bool[kv.first] = b.load_function(b.t_bool, kv.second);
        state.sreg_bool_narrowed[kv.first] = true;
    }
    if (block_ != UINT32_MAX) load_portable_mask_half_types(b, state, e.plan.blocks.starts[block_]);
    if (mask_halves_)
        for (const auto& kv : e.vars.mask_halves)
            if (const auto half = mask_halves_->find(kv.first); half != mask_halves_->end()) {
                state.sreg_wave64_mask_half[kv.first] = b.load_function(b.t_bool, kv.second);
                state.sreg_wave64_mask_half_index[kv.first] = half->second;
            }
}

// A pair whose two halves both arrived is the 64-bit mask again.
void CaseReload::join_mask_halves() {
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
}

// A slot persisted in both domains holds only a placeholder in the one it did not last
// receive on every path here. Load just the live one, so emit_alu reloads the domain the
// CFG analysis typed (#4600); an untyped slot keeps both views.
bool CaseReload::slot_holds(const std::pair<int, int>& slot, bool mask) const {
    if (dispatch_ == kTerminalState || !tags_) return false;
    if (!b.is_compute && !b.is_fragment && b.wave_size != 32) return false;   // nobody types them
    const auto found = tags_->slot_domains.find(slot);
    return found != tags_->slot_domains.end() &&
           (mask ? is_mask_domain(found->second) : found->second == SpillSlotDomain::Data);
}

// A slot never written on some path reloads the prologue's zero: mark every reloaded slot
// (#4706) except one written on EVERY path from a defined word (defined_slots, #4714).
void CaseReload::load_lane_slots() {
    for (const auto& kv : e.vars.lane_words)
        if (!(e.vars.lane_masks.contains(kv.first) && slot_holds(kv.first, /*mask*/ true))) {
            state.vgpr_lane_slots[kv.first.first][kv.first.second] =
                b.load_function(b.t_u32, kv.second);
            // With a Bool variable beside this one, an untyped slot may have its value there.
            const bool lost = known_ && known_->untyped_slots.contains(kv.first) &&
                              e.vars.lane_masks.contains(kv.first);
            if (lost) state.lost_slots.insert(kv.first);
            if (lost || !known_ || !known_->defined_slots.contains(kv.first))
                state.lane_slot_merge_placeholder.insert(kv.first);
        }
    for (const auto& kv : e.vars.lane_masks)
        if (!(e.vars.lane_words.contains(kv.first) && slot_holds(kv.first, /*mask*/ false)))
            state.vgpr_lane_mask_slots[kv.first.first][kv.first.second] =
                b.load_function(b.t_bool, kv.second);
    const auto& partly = e.plan.storage.partly_written_spills;
    if (block_ != UINT32_MAX && block_ < partly.size())
        for (const auto& slot : partly[block_]) {
            state.lost_slots.insert(slot);
            state.lane_slot_merge_placeholder.insert(slot);
        }
    const auto& ended = e.plan.storage.ended_spills;
    if (dispatch_ == kTerminalState || block_ == UINT32_MAX || block_ >= ended.size()) return;
    const auto end_slot = [](auto& slots, const std::pair<int, int>& slot) {
        const auto lanes = slots.find(slot.first);
        if (lanes == slots.end()) return;
        lanes->second.erase(slot.second);
        if (lanes->second.empty()) slots.erase(lanes);
    };
    for (const auto* gone : {&ended[block_], &e.plan.storage.unwritten_spills[block_]})
        for (const auto& slot : *gone) {
            end_slot(state.vgpr_lane_slots, slot);
            end_slot(state.vgpr_lane_mask_slots, slot);
        }
    // Without a slot left the register is a vector again.
    for (const auto& [vgpr, lane] : ended[block_])
        if (!state.vgpr_lane_slots.contains(vgpr) && !state.vgpr_lane_mask_slots.contains(vgpr))
            state.invalidated_vgpr_lane_slots.insert(vgpr);
}

void CaseReload::load_flags() {
    const bool live_scalar_scc = !filters_wave64_ || (tags_ && tags_->scalar_scc);
    state.scc = live_scalar_scc ? b.load_function(b.t_bool, e.vars.scc) : 0;
    const bool live_vcc =
        filters_wave64_ ? holds_mask(106) : (!tags_ || tags_->mask_words.contains(106));
    state.vcc = live_vcc ? b.load_function(b.t_bool, e.vars.vcc) : 0;
    const bool live_exec =
        !e.request.packet_masks || e.initial.exec ||
        (block_ != UINT32_MAX &&
         e.request.packet_masks->defined_before(e.plan.blocks.starts[block_], kPacketInitialExec));
    state.exec = live_exec ? b.load_function(b.t_bool, e.vars.exec) : 0;
}

// `sv` has a Function variable for every statically observed scalar lifetime, including
// zero placeholders stored while the same physical pair carries only a Bool-domain mask.
// Do not let those placeholders shadow the live mask after a dispatcher reload. A genuinely
// dual-domain value (an inline/native-ballot S_MOV or scalar CSELECT-to-VCC) retains exact
// scalar-word MUST facts and therefore keeps its scalar loads.
void CaseReload::withdraw_mask_placeholders() {
    for (int base : tags_->mask_pairs) {
        for (int word = base; word < base + 2; ++word) {
            if (tags_->scalar_words.contains(word)) continue;
            state.sreg.erase(word);
            state.sreg_input.erase(word);
        }
    }
}

// Every referenced scalar has a Function variable, initialized to zero even when the
// architectural word has no value on this path. The Wave64 MUST analysis is its separate
// validity tag: remove all absent ordinary/special scalar words before emitting a case so
// an uninitialized M0/SGPR cannot become a valid zero merely by crossing the dispatcher.
void CaseReload::withdraw_absent_scalars() {
    for (int root : b.native_logical_word_roots)
        for (int word : {root, root + 1})
            if (!tags_->scalar_words.contains(word))
                state.unavailable_saved_mask_words.insert(word);
    if (block_ != UINT32_MAX)
        load_missing_saved_mask_words(state, tags_->ambiguous_pairs, tags_->scalar_words);
    const auto absent = [&](const auto& word) {
        return word.first <= 124 && !tags_->scalar_words.contains(word.first);
    };
    std::erase_if(state.sreg, absent);
    std::erase_if(state.sreg_input, absent);
    if (dispatch_ == kTerminalState)
        for (int word : tags_->scalar_words)
            if (state.sreg.contains(word) && !sreg_word_may_be_fabricated(state, word))
                state.terminal_wave64_scalar_words.insert(word);
}

// An entry block the MUST walk never reached (only edges it does not model lead there:
// s_trap, proven_exit_target) gets no filtering above, so no reloaded word is proven.
// Mark them all, and SCC, so the fragment projection refuses in such a case (#4725).
void CaseReload::mark_all_scalars_unproven() {
    for (const auto* words : {&state.sreg, &state.sreg_input})
        for (const auto& kv : *words)
            if (kv.first <= 124) state.sreg_merge_placeholder.insert(kv.first);
    state.scc_merge_placeholder = true;
}

void CaseReload::enter_wave32_masks() {
    for (int reg : tags_->mask_words) {
        state.sreg.erase(reg);
        state.sreg_input.erase(reg);
        state.sreg_bool_b32.insert(reg);
        if (reg == 106) {
            state.sreg_bool[106] = state.vcc;
            state.sreg_bool_narrowed[106] = true;
        }
    }
}

// CONFIDENCE: HIGH -- the variable holds what this invocation last spilled at the offset. That is
// the slot's word only while M0 is what it was, and only in lanes whose spills are proven: the facts
// answer both, so every lane they do not name is marked missing.
void CaseReload::load_addtid_slots() {
    if (dispatch_ == kTerminalState || !tags_ || !known_ || e.vars.addtid_words.empty()) return;
    // A case that writes the same constant to M0 again still addresses the same slots.
    if (const auto m0 = state.sreg.find(124); tags_->addtid_m0 && m0 != state.sreg.end())
        m0->second = b.uconst(*tags_->addtid_m0);
    const uint32_t base = addtid_slot_base(e, state);
    if (!base) return;
    for (const uint32_t offset : e.plan.addtid_slots.used[dispatch_]) {
        const uint64_t key = addtid_slot_key(base, offset);
        state.lds_addtid[key] = b.load_function(b.t_u32, e.vars.addtid_words.at(offset));
        auto& marks = state.lds_addtid_marks[key];
        marks.memory = true;
        marks.placeholder = marks.hard =
            !known_->full_addtid_slots.contains(addtid_spill_word(offset));
        if (marks.hard) marks.spilled_exec = ScalarSourceMarks::kNoSpilledExec;
    }
}

void CaseReload::restore_active_words() {
    if (dispatch_ == kTerminalState || !known_) return;
    restore_active_vector_words(known_->exec_vectors, state);
    for (const int reg : known_->exec_scalars) scope_scalar_to_exec(state, reg);
}

// Wave32 keeps every loaded word and marks the ones that are not a value: a word whose variable
// was not written last, and every word of a block the solver never reached.
void CaseReload::mark_missing_wave32_words() {
    if (!known_ || !tags_) {
        for (const auto& [reg, value] : state.sreg) state.sreg_merge_placeholder.insert(reg);
        for (const auto& [reg, value] : state.vreg) {
            auto& mark = state.vreg_source_marks[reg];
            mark.placeholder = mark.hard = true;
        }
        state.scc_merge_placeholder = true;
        state.vector_full_exec = false;
        return;
    }
    mark_missing_words(*known_, state);
    for (const auto& [reg, value] : state.sreg)
        if (!tags_->scalar_words.contains(reg)) state.sreg_merge_placeholder.insert(reg);
    if (!tags_->scalar_scc) state.scc_merge_placeholder = true;
}

RegState CaseReload::run() {
    copy_region_analyses();
    load_registers();
    note_zero_seeds();
    withdraw_entry_m0();
    load_masks();
    join_mask_halves();
    if (b.wave_size == 32 && e.plan.validity.tracked)
        mark_missing_wave32_words();
    else if (known_)
        mark_missing_words(*known_, state);
    load_lane_slots();
    load_flags();
    if (filters_wave64_ && tags_) {
        withdraw_mask_placeholders();
        withdraw_absent_scalars();
    } else if (filters_wave64_) {
        mark_all_scalars_unproven();
    }
    if (!filters_wave64_ && tags_) enter_wave32_masks();
    state.exec_narrowed = true;   // state-machine joins may carry a narrowed EXEC edge
    load_addtid_slots();
    restore_active_words();
    if (b.ngg_workgroup_shell)
        restore_ngg_row_source_state(b, state, b.ngg_ordinary_row_sources, e.plan.blocks.starts,
                                     e.plan.groups.blocks, dispatch_, e.plan.shape.end_pc,
                                     b.ngg_full_exec_pcs.contains(e.plan.shape.end_pc));
    return std::move(state);
}

}   // namespace

void mark_missing_words(const EntryValidity& entry, RegState& state) {
    state.vector_full_exec = entry.exec_full;
    state.lost_scalars = entry.lost_scalars;
    for (int word : entry.missing_scalars)
        if (word == kSccOperand)
            state.scc_merge_placeholder = true;
        else
            state.sreg_merge_placeholder.insert(word);
    for (int reg : entry.missing_vectors) {
        auto& mark = state.vreg_source_marks[reg];
        mark.placeholder = mark.hard = true;
        mark.arbitrary = !entry.hard_vectors.contains(reg);
    }
    for (int reg : entry.loaded_vectors) state.vreg_source_marks[reg].memory = true;
    state.sreg_memory_pattern.insert(entry.loaded_scalars.begin(), entry.loaded_scalars.end());
    state.lane_slot_memory_pattern.insert(entry.loaded_slots.begin(), entry.loaded_slots.end());
}

uint32_t vgpr_or_zero(DispatchEmission& e, const RegState& state, const Rdna2Inst& in, int reg) {
    const auto value = state.vreg.find(reg);
    if (value == state.vreg.end()) {
        note_missing_register_read(e.b, in, PlaceholderFile::Vector, reg);
        return e.zero;
    }
    note_zero_seeded_read(e.b, in, PlaceholderFile::Vector, reg, value->second);
    return value->second;
}

RegState load_state(DispatchEmission& e, uint32_t dispatch) {
    return CaseReload(e, dispatch).run();
}

namespace {
// Whether the variable of a scalar word already holds what this case leaves in the state: save_state
// stored it, or the case loaded it and wrote nothing of it. A read may put the other form of a pair
// into the state (take_mask_words), which no variable has.
struct StoredForms {
    const std::unordered_set<int>& writes;
    const BlockTags* entry;

    bool mask(int base) const {
        if (base == 106) return true;   // VCC is stored by every case
        if (writes.contains(base)) return true;
        return entry && entry->mask_pairs.contains(base) && !writes.contains(base + 1);
    }
    bool word(int word) const {
        if (writes.contains(word)) return true;
        // A compare may write VCC without naming it.
        return came_in(word) && word != 106 && word != 107;
    }
    bool came_in(int word) const { return entry && entry->scalar_words.contains(word); }
};

// The next block has each pair as a mask or as two dwords (Wave64MaskFlow::join_words). Stores the
// form it wants where this case leaves the other one: the bit of this lane, or the ballot.
bool store_other_form(DispatchEmission& e, RegState& state, uint32_t dispatch,
                      const std::set<int>& service_words) {
    auto& b = e.b;
    if (!mask_gives_words(b)) return true;
    const uint32_t last = e.plan.groups.blocks[dispatch].back();
    const uint32_t first = e.plan.groups.blocks[dispatch].front();
    const StoredForms stored{e.plan.groups.scalar_writes[dispatch], e.plan.tags.at(first)};
    std::set<int> masks, words;
    for (const uint32_t next : e.plan.blocks.successors[last])
        if (const BlockTags* tags = e.plan.tags.at(next)) {
            masks.insert(tags->mask_pairs.begin(), tags->mask_pairs.end());
            words.insert(tags->scalar_words.begin(), tags->scalar_words.end());
        }
    const auto refuse = [&](const char* reason, char kind, int word) {
        const std::string text = std::string(reason) + ' ' + kind + std::to_string(word);
        return reject_cfg(b, e.plan.blocks.starts[last], text.c_str());
    };
    // The flow gives a pair a form at every join, also where no path reads it any more. Its variable
    // then keeps what it has. The other successor may read the pair as two dwords.
    const auto unread = [&](std::set<int> BlockTags::* form, int named, int first_word, int count) {
        if (!e.unread) e.unread.emplace(e.request.code, e.request.dwords, b.wave_size);
        return std::ranges::all_of(e.plan.blocks.successors[last], [&](uint32_t next) {
            const BlockTags* tags = e.plan.tags.at(next);
            if (!tags || !(tags->*form).contains(named)) return true;
            for (int word = first_word; word < first_word + count; ++word)
                if (!e.unread->unread_from(e.plan.blocks.starts[next], static_cast<uint32_t>(word)))
                    return false;
            return true;
        });
    };
    const auto unread_mask = [&](int base) {
        return unread(&BlockTags::mask_pairs, base, base, 2);
    };
    // A launch value stays outside `sreg` until something is written there.
    const auto dword = [&](int word) -> std::optional<uint32_t> {
        if (const auto held = state.sreg.find(word); held != state.sreg.end()) return held->second;
        const auto launch = state.sreg_input.find(word);
        if (stored.writes.contains(word)) return std::nullopt;
        if (launch != state.sreg_input.end()) return launch->second;
        // The flow counts a register that was never loaded as a word. Without a variable nothing
        // reads it as one: it is the zero that stands for it (Wave64MaskFlow::seed_unloaded_words).
        // A register that was written may have held half a mask, which is lost.
        if (arbitrary_placeholder_retry_active() && stored.came_in(word) &&
            !e.vars.sgprs.contains(word) && !state.sreg_written.contains(word))
            return b.uconst(0);
        return std::nullopt;
    };
    // A pair or word without a variable is named nowhere in the region.
    for (const int base : masks) {
        if (base != 106 && !e.vars.masks.contains(base)) continue;
        const uint32_t variable = base == 106 ? e.vars.vcc : e.vars.masks.at(base);
        const auto held = state.sreg_bool.find(base);
        uint32_t own = base == 106 ? state.vcc : held == state.sreg_bool.end() ? 0 : held->second;
        if (own && stored.mask(base)) continue;
        if (service_words.contains(base) || service_words.contains(base + 1)) {
            // The common phase stores a mask that a service gives.
            if (own || (!state.sreg.contains(base) && !state.sreg.contains(base + 1))) continue;
            return refuse("mask-form-after-service", 'm', base);
        }
        if (!own) {
            const auto lo = dword(base), hi = dword(base + 1);
            if (!lo || !hi) {
                if (unread_mask(base)) continue;
                return refuse("mask-form-unavailable", 'm', base);
            }
            // The mask of a pixel program is read without its origin, so a pattern that is no ballot
            // of this wave stops here (scalar_pair_lane_bit).
            // Half a pair may hold a number while the other half keeps its part of a saved mask.
            const auto read_pattern = [&](int word) {
                return state.sreg_memory_pattern.contains(word) &&
                       !unread(&BlockTags::mask_pairs, base, word, 1);
            };
            if (b.is_fragment && (read_pattern(base) || read_pattern(base + 1))) {
                return refuse("mask-from-a-pattern", 'm', base);
            }
            // Whether the two dwords have a value is judged where they are read (EntryValidity).
            own = lane_bit_of_words(b, *lo, *hi);
        }
        b.store_function(variable, own);
    }
    for (const int word : words) {
        if (!e.vars.sgprs.contains(word)) continue;
        const bool held =
            state.sreg.contains(word) && !state.unavailable_saved_mask_words.contains(word);
        if (held && stored.word(word)) continue;
        const uint32_t value = held ? state.sreg.at(word) : mask_word_by_ballot(b, state, word);
        if (service_words.contains(word)) {
            if (held || !value) continue;   // the common phase stores it
            return refuse("mask-form-after-service", 's', word);
        }
        if (value) b.store_function(e.vars.sgprs.at(word), value);
        // save_state marked a word whose value is lost, and nothing changed one the case never had.
        else if (!stored.came_in(word) && !stored.writes.contains(word) &&
                 !scalar_word_lost(state, word) &&
                 !unread(&BlockTags::scalar_words, word, word, 1)) {
            if (state.sreg_merge_placeholder.contains(word)) doubt_unwritten_word();
            return refuse("mask-form-unavailable", 's', word);
        }
    }
    return true;
}
}   // namespace

bool save_state(DispatchEmission& e, RegState& state, uint32_t dispatch,
                const std::set<int>& service_words) {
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
    auto& dropped = b.lost_scalars.dispatchers.back().cases[dispatch].dropped;
    const BlockTags* entry = e.plan.tags.at(groups.blocks[dispatch].front());
    for (const auto& kv : vars.sgprs) {
        if (!groups.scalar_writes[dispatch].contains(kv.first)) {
            // A word that did not come in was lost by a case before this one, which has said so.
            const bool came_in = !entry || entry->scalar_words.contains(kv.first) ||
                                 kv.first == 106 || kv.first == 107;
            if (came_in && scalar_word_lost(state, kv.first) && !service_words.contains(kv.first))
                dropped.emplace_back(kv.second, lost_scalar_marker(b, kv.first));
            continue;
        }
        auto it = state.sreg.find(kv.first);
        // The common phase after the switch stores what a service writes.
        const bool lost = scalar_word_lost(state, kv.first) && !service_words.contains(kv.first);
        const uint32_t missing = lost ? lost_scalar_edge_marker(b, state, kv.first) : e.zero;
        b.store_function(kv.second, it == state.sreg.end() ? missing : it->second);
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
    if (const uint32_t base = vars.addtid_words.empty() ? 0 : addtid_slot_base(e, state))
        for (const uint32_t offset : e.plan.addtid_slots.spilled[dispatch])
            if (const auto slot = state.lds_addtid.find(addtid_slot_key(base, offset));
                slot != state.lds_addtid.end())
                b.store_function(vars.addtid_words.at(offset), slot->second);
    uint32_t scc = state.scc;
    if (!scc) scc = service_words.contains(kLostScc) ? b.bfalse() : lost_scc_marker(b);
    b.store_function(vars.scc, scc);
    // A number in VCC whose bits no lowering could give to the lanes: false would be a mask the guest
    // never had.
    const bool vcc_lost = !state.vcc && !service_words.contains(kLostVccMask) &&
                          (state.sreg_written.contains(106) ||
                           (b.wave_size == 64 && state.sreg_written.contains(107)));
    b.store_function(vars.vcc, state.vcc ? state.vcc : vcc_lost ? lost_vcc_mask_marker(b) : e.no);
    if (!request.packet_masks || state.exec) b.store_function(vars.exec, state.exec);
    return store_other_form(e, state, dispatch, service_words);
}

}   // namespace prosper::gpu::dispatcher
