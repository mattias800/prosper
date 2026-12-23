// region_entry.cpp -- see region_entry.hpp.
#include "gpu/recompiler/dispatcher/region_entry.hpp"

#include "gpu/recompiler/rdna2_reg_state.hpp"

namespace prosper::gpu::dispatcher {

using namespace ir::analysis;

namespace {

// CONFIDENCE: HIGH -- a scalar without a value is stored as zero (RegisterVariables::initialize),
// which hardware need not hold, and a placeholder mark says the same of one with a value. The words
// of a bound descriptor are the launch's until something writes them.
WordFact scalar_entry(const RegState& rs, int reg, const std::set<int>& direct_descriptors) {
    const bool bound = direct_descriptors.contains(reg) && !rs.sreg_written.contains(reg);
    const bool held = rs.sreg.contains(reg) || rs.sreg_input.contains(reg);
    return uniform_fact(bound || (held && !sreg_word_may_be_fabricated(rs, reg)) ? Validity::Defined
                                                                                 : Validity::Hard);
}

// A lane mask lives in a Bool variable beside the scalar ones. Where the words are held as data
// too, they stay data: a pair of plain words can be read as a mask.
void add_masks(const RegState& rs, uint32_t wave_size, RegionEntry& entry) {
    const auto add = [&](int base, bool one_word) {
        const auto set = [&](int reg, Domain half) {
            WordFact& word = entry.words[scalar_word(reg)];
            // One fact cannot say that the mask is good and the dword beside it is not, and the
            // dispatcher copies the dword too.
            const bool dword = rs.sreg.contains(reg) || rs.sreg_input.contains(reg);
            if (word.defined_in != kAllLanes && !dword)
                word = uniform_fact(Validity::Defined, half);
        };
        if (wave_size == 32) {
            set(base, Domain::Data);
            if (!one_word) set(base + 1, Domain::Data);
        } else if (!one_word) {
            set(base, Domain::MaskLo);
            set(base + 1, Domain::MaskHi);
        }
    };
    for (const auto& [base, value] : rs.sreg_bool)
        if (value && base < kVccWord) add(base, rs.sreg_bool_b32.contains(base));
}

// CONFIDENCE: HIGH -- the marks' own meaning (ScalarSourceMarks): a hard placeholder misses lanes
// outside its owner only, and `arbitrary` says none of the missing ones is a value hardware knows.
// A loop assumption that is still open counts as held, as it does for the mark's other readers.
WordFact vector_entry(const RegState& rs, int reg, LaneSet entry_exec) {
    const auto mark = rs.vreg_source_marks.find(reg);
    if (mark == rs.vreg_source_marks.end() || !(mark->second.placeholder || mark->second.hard)) {
        const auto value = rs.vreg.find(reg);
        return uniform_fact(value != rs.vreg.end() && value->second ? Validity::Defined
                                                                    : Validity::Hard);
    }
    WordFact fact;
    const bool confined = mark->second.placeholder && mark->second.hard;
    if (confined && mark->second.outside_exec && mark->second.outside_exec == rs.exec)
        fact.defined_in = fact.no_hard_in = entry_exec;
    if (confined && mark->second.arbitrary) fact.no_hard_in = kAllLanes;
    return fact;
}

}   // namespace

WordFactOptions region_options(const RegState& initial, uint32_t wave_size) {
    WordFactOptions options;
    options.wave_size = wave_size;
    options.native_interpolation = initial.vector_native_interpolation;
    options.entry_exec_full = initial.exec && !initial.exec_narrowed;
    return options;
}

RegionEntry region_entry(const RegState& initial, uint32_t wave_size,
                         const std::set<int>& direct_descriptors, LaneSet entry_exec) {
    RegionEntry entry;
    entry.options = region_options(initial, wave_size);
    for (int reg = 0; reg <= kM0Word; ++reg)
        entry.words[scalar_word(reg)] = scalar_entry(initial, reg, direct_descriptors);
    add_masks(initial, wave_size, entry);
    // CONFIDENCE: HIGH -- every shell starts with a false VCC mask and SCC of its own making, which
    // no launch provides, and RegState does not say whether an id is that false, was merged with it
    // or was handed on by a phase that never wrote it. So neither is a value here. VCC words held
    // as scalar data have marks of their own and are answered above.
    entry.words[kSccWord] = uniform_fact(Validity::Hard);
    for (int reg = 0; reg < kVgprEnd - kVgprWords; ++reg)
        entry.words[vgpr_word(reg)] = vector_entry(initial, reg, entry_exec);
    return entry;
}

}   // namespace prosper::gpu::dispatcher
