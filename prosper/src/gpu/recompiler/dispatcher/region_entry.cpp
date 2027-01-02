// region_entry.cpp -- see region_entry.hpp.
#include "gpu/recompiler/dispatcher/region_entry.hpp"

#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"

namespace prosper::gpu::dispatcher {

using namespace ir::analysis;

namespace {

// CONFIDENCE: HIGH -- a scalar without a value is stored as zero (RegisterVariables::initialize),
// which hardware need not hold, and a placeholder mark says the same of one with a value. The words
// of a bound descriptor are the launch's until something writes them.
WordFact scalar_entry(const RegState& rs, int reg, const std::set<int>& direct_descriptors,
                      const std::set<int>& unloaded) {
    const bool bound = direct_descriptors.contains(reg) && !rs.sreg_written.contains(reg);
    const bool held = rs.sreg.contains(reg) || rs.sreg_input.contains(reg);
    const bool defined = bound || (held && !sreg_word_may_be_fabricated(rs, reg));
    WordFact fact = uniform_fact(defined                  ? Validity::Defined
                                 : unloaded.contains(reg) ? Validity::Arbitrary
                                                          : Validity::Hard);
    fact.loaded = rs.sreg_memory_pattern.contains(reg);
    return fact;
}

// A lane mask lives in a Bool variable beside the scalar ones, and either half of it may be held as a
// dword too.
void add_masks(const RegState& rs, uint32_t wave_size, RegionEntry& entry) {
    // One fact cannot say that the mask is good and the dword beside it is not, and the dispatcher
    // copies the dword too: such a word keeps what the dword says.
    const auto placeholder_beside = [&](int reg) {
        return entry.words[scalar_word(reg)].defined_in != kAllLanes &&
               (rs.sreg.contains(reg) || rs.sreg_input.contains(reg));
    };
    const auto add = [&](int base, bool one_word) {
        if (wave_size == 32) {
            for (int reg = base; reg <= base + !one_word; ++reg)
                if (!placeholder_beside(reg))
                    entry.words[scalar_word(reg)] = uniform_fact(Validity::Defined);
            return;
        }
        if (one_word) return;
        for (const Domain half : {Domain::MaskLo, Domain::MaskHi}) {
            const int reg = base + (half == Domain::MaskHi);
            if (placeholder_beside(reg)) continue;
            WordFact& word = entry.words[scalar_word(reg)];
            word = uniform_fact(Validity::Defined,
                                word.defined_in == kAllLanes ? Domain::DataAndBool : half);
            word.mask = kEntryMasks + static_cast<uint32_t>(base);
        }
    };
    for (const auto& [base, value] : rs.sreg_bool)
        if (value && base < kVccWord) add(base, rs.sreg_bool_b32.contains(base));
    if (rs.vcc && rs.vcc == rs.phase_end_proof.vcc) add(kVccWord, wave_size == 32);
}

// CONFIDENCE: HIGH -- the marks' own meaning (ScalarSourceMarks): a hard placeholder misses lanes
// outside its owner only, and `arbitrary` says none of the missing ones is a value hardware knows.
// A loop assumption that is still open counts as held, as it does for the mark's other readers.
WordFact vector_entry(const RegState& rs, int reg) {
    const auto mark = rs.vreg_source_marks.find(reg);
    if (mark == rs.vreg_source_marks.end() || !(mark->second.placeholder || mark->second.hard)) {
        const auto value = rs.vreg.find(reg);
        return uniform_fact(value != rs.vreg.end() && value->second ? Validity::Defined
                                                                    : Validity::Hard);
    }
    WordFact fact;
    const bool confined = mark->second.placeholder && mark->second.hard;
    if (confined && mark->second.outside_exec && mark->second.outside_exec == rs.exec)
        fact.defined_in = fact.no_hard_in = kEntryLanes;
    if (confined && mark->second.arbitrary) fact.no_hard_in = kAllLanes;
    return fact;
}

WordFactOptions region_options(const RegState& initial, uint32_t wave_size) {
    WordFactOptions options;
    options.wave_size = wave_size;
    options.native_interpolation = initial.vector_native_interpolation;
    options.entry_exec_full = initial.exec && !initial.exec_narrowed;
    return options;
}

}   // namespace

std::set<int> unloaded_scalars_at(const RegState& initial, uint32_t pc) {
    std::set<int> unloaded;
    if (!arbitrary_placeholder_retry_active() || !initial.placeholder_origin_program)
        return unloaded;
    for (int reg = 0; reg <= kVccWord + 1; ++reg)
        if (placeholder_roots_are_unloaded(placeholder_roots_before(
                *initial.placeholder_origin_program, pc, {{PlaceholderFile::Scalar, reg}})))
            unloaded.insert(reg);
    return unloaded;
}

RegionEntry region_entry(const RegState& initial, uint32_t wave_size,
                         const std::set<int>& direct_descriptors, const std::set<int>& unloaded) {
    RegionEntry entry;
    entry.options = region_options(initial, wave_size);
    for (int reg = 0; reg <= kM0Word; ++reg)
        entry.words[scalar_word(reg)] = scalar_entry(initial, reg, direct_descriptors, unloaded);
    add_masks(initial, wave_size, entry);
    // CONFIDENCE: HIGH -- every shell starts with a false VCC mask and SCC of its own making, which
    // no launch provides, and RegState does not say whether an id is that false, was merged with it
    // or was handed on by a phase that never wrote it. So neither is a value here, except one that
    // the phase before proved (VCC: add_masks). VCC words held as scalar data have marks of their
    // own and are answered above.
    const auto& proof = initial.phase_end_proof;
    const bool scc = initial.scc && initial.scc == proof.scc && !initial.scc_merge_placeholder;
    entry.words[kSccWord] = uniform_fact(scc ? Validity::Defined : Validity::Hard);
    for (int reg = 0; reg < kVgprEnd - kVgprWords; ++reg)
        entry.words[vgpr_word(reg)] = vector_entry(initial, reg);
    for (const auto& [vgpr, lanes] : initial.vgpr_lane_slots)
        for (const auto& [lane, value] : lanes)
            if (value && !initial.lane_slot_merge_placeholder.contains({vgpr, lane}))
                entry.options.entry_slots.insert(lane_slot(vgpr, lane));
    for (const auto& [slot, proved] : proof.mask_slots) {
        const auto lanes = initial.vgpr_lane_mask_slots.find(slot.first);
        if (lanes == initial.vgpr_lane_mask_slots.end()) continue;
        const auto value = lanes->second.find(slot.second);
        if (value != lanes->second.end() && value->second == proved)
            entry.options.entry_slots.insert(lane_slot(slot.first, slot.second));
    }
    return entry;
}

void seed_word_census(const RegState& initial, uint32_t wave_size, uint32_t pc, bool launch) {
    if (!word_launch_wanted()) return;
    const RegionEntry entry = region_entry(initial, wave_size);
    seed_word_launch({entry.words, entry.options, pc}, launch);
}

}   // namespace prosper::gpu::dispatcher
