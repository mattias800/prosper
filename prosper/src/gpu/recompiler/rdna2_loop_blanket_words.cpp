// See rdna2_loop_blanket_words.hpp.
#include "gpu/recompiler/rdna2_loop_blanket_words.hpp"

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu {

PlaceholderWord blanket_word_origin(int word) {
    if (word == kSccBlanketWord) return {PlaceholderFile::Scc};
    if (slot_blanket_word(word)) {
        const auto [vgpr, lane] = slot_of_blanket_word(word);
        return {PlaceholderFile::Spill, vgpr, lane};
    }
    if (vector_blanket_word(word))
        return {PlaceholderFile::Vector, (word - kVectorBlanketBase) % kArbitraryOutsideRootOffset};
    return {PlaceholderFile::Scalar, word};
}

std::string blanket_word_name(int word) {
    const auto origin = blanket_word_origin(word);
    const auto number = std::to_string(origin.reg);
    switch (origin.file) {
        case PlaceholderFile::Scc: return "SCC";
        case PlaceholderFile::Spill: return "v" + number + "[" + std::to_string(origin.lane) + "]";
        case PlaceholderFile::Vector: return "v" + number;
        default: return "s" + number;
    }
}

ScalarSourceMarks lane_slot_marks(const RegState& rs, LaneSlotKey slot) {
    ScalarSourceMarks marks;
    marks.memory = rs.lane_slot_memory_pattern.contains(slot);
    marks.placeholder = rs.lane_slot_merge_placeholder.contains(slot);
    if (!marks.placeholder) return marks;
    const auto assumed = rs.lane_slot_loop_blanket.find(slot);
    marks.hard = assumed == rs.lane_slot_loop_blanket.end();
    if (!marks.hard) marks.blanket_roots = assumed->second;
    return marks;
}

void record_lane_slot_marks(RegState& rs, LaneSlotKey slot, const ScalarSourceMarks& marks) {
    if (marks.placeholder)
        rs.lane_slot_merge_placeholder.insert(slot);
    else
        rs.lane_slot_merge_placeholder.erase(slot);
    if (marks.placeholder && !marks.hard)
        rs.lane_slot_loop_blanket[slot] = marks.blanket_roots;
    else
        rs.lane_slot_loop_blanket.erase(slot);
    if (marks.memory)
        rs.lane_slot_memory_pattern.insert(slot);
    else
        rs.lane_slot_memory_pattern.erase(slot);
}

void join_lane_slot_marks(RegState& rs, const std::set<LaneSlotKey>& other,
                          const LaneSlotBlankets& other_blanket) {
    std::erase_if(rs.lane_slot_loop_blanket, [&](const auto& entry) {
        return other.contains(entry.first) && !other_blanket.contains(entry.first);
    });
    for (const auto& slot : other) {
        const bool here = rs.lane_slot_merge_placeholder.contains(slot);
        const bool here_hard = here && !rs.lane_slot_loop_blanket.contains(slot);
        rs.lane_slot_merge_placeholder.insert(slot);
        const auto assumed = other_blanket.find(slot);
        if (here_hard || assumed == other_blanket.end()) continue;
        rs.lane_slot_loop_blanket[slot].insert(assumed->second.begin(), assumed->second.end());
    }
}

ScalarSourceMarks scc_marks(const RegState& rs) {
    ScalarSourceMarks marks;
    marks.placeholder = !rs.scc || rs.scc_merge_placeholder;
    marks.hard = marks.placeholder && (!rs.scc || rs.scc_loop_blanket.empty());
    if (marks.placeholder && !marks.hard) marks.blanket_roots = rs.scc_loop_blanket;
    return marks;
}

void assume_carried_slots_and_scc(const RegState& preheader,
                                  std::map<int, std::set<uint64_t>>& carried) {
    const auto assume = [&](int word, const ScalarSourceMarks& marks) {
        if (!marks.placeholder || !marks.hard) carried[word] = marks.blanket_roots;
    };
    const auto assume_slots = [&](const auto& file) {
        for (const auto& [vgpr, lanes] : file)
            for (const auto& [lane, value] : lanes)
                if (value)
                    assume(blanket_word_of_slot({vgpr, lane}),
                           lane_slot_marks(preheader, {vgpr, lane}));
    };
    assume_slots(preheader.vgpr_lane_slots);
    assume_slots(preheader.vgpr_lane_mask_slots);
    assume(kSccBlanketWord, scc_marks(preheader));
}

void mark_carried_slots_and_scc(RegState& rs, const std::vector<Rdna2Inst>& ins, uint32_t lo,
                                uint32_t hi, const std::map<int, std::set<uint64_t>>& carried) {
    const auto header_marks = [&](int word) {
        ScalarSourceMarks marks;
        marks.placeholder = true;
        const auto assumed = carried.find(word);
        marks.hard = assumed == carried.end();
        if (marks.hard) return marks;
        marks.blanket_roots = assumed->second;   // the enclosing loops', and this header's own
        marks.blanket_roots.insert(blanket_root(lo, word));
        return marks;
    };
    rs.scc_merge_placeholder = true;
    rs.scc_loop_blanket = header_marks(kSccBlanketWord).blanket_roots;
    for (const Rdna2Inst& in : ins) {
        if (in.pc < lo || in.pc >= hi || in.fmt != Rdna2Format::VOP3 || in.opcode != 0x361 ||
            in.src[1].kind != OperandKind::InlineInt)
            continue;
        const LaneSlotKey slot{in.dst.value, in.src[1].value};
        auto marks = header_marks(blanket_word_of_slot(slot));
        marks.memory = rs.lane_slot_memory_pattern.contains(slot);
        record_lane_slot_marks(rs, slot, marks);
    }
}

}   // namespace prosper::gpu
