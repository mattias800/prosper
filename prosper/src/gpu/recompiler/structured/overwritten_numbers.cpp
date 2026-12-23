// overwritten_numbers.cpp -- see overwritten_numbers.hpp.
#include "gpu/recompiler/structured/overwritten_numbers.hpp"

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu::structured {

namespace {

// Whether `reg` is a word of a lane mask in an SGPR or a pair. VCC's mask has its own readers.
bool is_saved_mask(const RegState& rs, int reg) {
    if (reg == 106 || reg == 107) return false;
    return rs.sreg_bool.contains(reg) ||
           (rs.sreg_bool.contains(reg - 1) && !rs.sreg_bool_b32.contains(reg - 1));
}

}   // namespace

template <typename Visit>
void OverwrittenNumbers::visit_words(uint32_t lo, uint32_t hi, Visit&& visit) const {
    const bool pair = walk_.b.wave_size != 32;
    for (const Rdna2Inst& in : walk_.q.ins) {
        if (in.pc < lo || in.pc >= hi) continue;
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            for (uint32_t i = 0; i < width; ++i) {
                const int reg = base + static_cast<int>(i);
                if (reg >= 0 && reg < 108) visit(reg);
            }
        });
        if (writes_vcc_as_mask(in))
            for (int reg = 106; reg <= (pair ? 107 : 106); ++reg) visit(reg);
    }
}

void OverwrittenNumbers::add_range(uint32_t lo, uint32_t hi, std::set<int>& carried) {
    const auto& before = walk_.rs;
    const auto& promoted = walk_.promoted_fragment_masks;
    visit_words(lo, hi, [&](int reg) {
        if (carried.contains(reg) || promoted.contains(reg) || promoted.contains(reg - 1)) return;
        if (!before.sreg.contains(reg) && !before.sreg_input.contains(reg)) {
            others_.insert(reg);
            return;
        }
        carried.insert(reg);
        carried_.insert(reg);
    });
}

void OverwrittenNumbers::prefer_masks(uint32_t lo, uint32_t hi, RegState& entry,
                                      std::set<int>& carried) {
    const auto written_as_number = [&](int reg) {
        for (const Rdna2Inst& in : walk_.q.ins) {
            if (in.pc < lo || in.pc >= hi) continue;
            bool number = false;
            for_each_scalar_write(in, [&](int base, uint32_t width) {
                if (reg < base || reg >= base + static_cast<int>(width)) return;
                number |= !scalar_write_is_b64_mask(in, base);
            });
            if (number) return true;
        }
        return false;
    };
    const auto carry_as_mask = [&](int pair) {
        for (int reg : {pair, pair + 1}) {
            if (!carried.contains(reg) || written_as_number(reg)) continue;
            entry.sreg.erase(reg);
            carried.erase(reg);
            carried_.erase(reg);
            others_.insert(reg);
        }
    };
    for (const auto& [reg, mask] : entry.sreg_bool)
        if (!entry.sreg_bool_b32.contains(reg) && reg != 106) carry_as_mask(reg);
    if (entry.vcc && walk_.b.wave_size == 64) carry_as_mask(106);
}

void OverwrittenNumbers::add_condition(uint32_t lo, uint32_t hi, std::set<int>& condition) const {
    visit_words(lo, hi, [&](int reg) {
        if (carried_.contains(reg)) condition.insert(reg);
    });
}

void OverwrittenNumbers::note_check(const RegState& check) {
    for (int reg : others_)
        if (const auto word = check.sreg.find(reg); word != check.sreg.end())
            others_at_check_.insert(*word);
}

void OverwrittenNumbers::note_edge(const RegState& edge, const std::set<int>& carried) {
    for (int reg : carried)
        if (scalar_word_lost(edge, reg)) lost_on_an_edge_.insert(reg);
}

void OverwrittenNumbers::leave_if(RegState& joined) const {
    for (int reg : others_) joined.sreg.erase(reg);
    // A read as a mask takes the number first. Where one edge has no number, only the mask is whole.
    // The mask's ballot would then answer a read as a number, so this needs every lane in the block.
    if (walk_.b.lost_scalars.loops_lanes_leave) return;
    for (int reg : lost_on_an_edge_)
        if (is_saved_mask(joined, reg)) joined.sreg.erase(reg);
}

void OverwrittenNumbers::leave_loop(RegState& joined, bool only_from_check) const {
    for (int reg : others_) joined.sreg.erase(reg);
    // The check block is the only way out: its value is the one after the loop.
    if (only_from_check) joined.sreg.insert(others_at_check_.begin(), others_at_check_.end());
}

}   // namespace prosper::gpu::structured
