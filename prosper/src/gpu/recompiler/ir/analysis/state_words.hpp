// state_words.hpp -- the state words the analysis tracks, and a dense index over the ones a
// program names.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

// A state word by its architectural number: 0..105 SGPRs, 106/107 VCC, 108..123 TTMP, 124 M0,
// 126/127 EXEC, then SCC and the VGPRs.
using WordId = uint16_t;
inline constexpr WordId kSgprWords = 106;
inline constexpr WordId kVccWord = 106;
inline constexpr WordId kM0Word = 124;
inline constexpr WordId kNullWord = 125;   // reads zero, ignores writes: never tracked
inline constexpr WordId kExecWord = 126;
inline constexpr WordId kSccWord = 128;
inline constexpr WordId kVgprWords = 256;
inline constexpr WordId kVgprEnd = 512;
// A read of something no fact describes (LDS_DIRECT, a source chosen through M0): always Hard.
inline constexpr WordId kUnknownWord = 512;
inline constexpr WordId kWordIds = 513;
inline constexpr WordId kNoWord = UINT16_MAX;
// Storage a compiler spills into, by the name an instruction gives it (spill_slots.hpp): one lane
// of a VGPR (v_writelane), which holds a scalar, and a graphics stage's LDS dword per lane
// (ds_write_addtid), which holds a VGPR.
inline constexpr WordId kLaneSlots = 1024;
inline constexpr WordId kLaneSlotEnd = kLaneSlots + 256 * 64;
// The two 16-bit halves of a VGPR some instruction writes one half of.
inline constexpr WordId kVgprHalves = kLaneSlotEnd;
inline constexpr WordId kVgprHalfEnd = kVgprHalves + 256 * 2;
inline constexpr WordId kAddtidSlots = 0x8000;
inline constexpr WordId kAddtidSlotEnd = kAddtidSlots + 0x4000;   // 64 KiB of dwords
// The halves of a slot that a VGPR with such halves is spilled to. Only slots of the first 32 KiB
// have them: every id fits a WordId.
inline constexpr WordId kAddtidHalves = kAddtidSlotEnd;
inline constexpr WordId kAddtidHalfEnd = kAddtidHalves + 0x1fff * 2;
constexpr bool is_lane_slot(WordId word) {
    return word >= kLaneSlots && word < kLaneSlotEnd;
}
constexpr bool is_vgpr_half(WordId word) {
    return word >= kVgprHalves && word < kVgprHalfEnd;
}
constexpr bool is_addtid_slot(WordId word) {
    return word >= kAddtidSlots && word < kAddtidSlotEnd;
}
constexpr bool is_addtid_half(WordId word) {
    return word >= kAddtidHalves && word < kAddtidHalfEnd;
}
// `slot` by its own word; kNoWord for a slot that has no halves.
constexpr WordId addtid_half(WordId slot, int half) {
    const int word = kAddtidHalves + (slot - kAddtidSlots) * 2 + half;
    return word < kAddtidHalfEnd ? static_cast<WordId>(word) : kNoWord;
}
constexpr WordId half_addtid(WordId half) {
    return static_cast<WordId>(kAddtidSlots + (half - kAddtidHalves) / 2);
}
constexpr WordId lane_slot(int vgpr, int lane) {
    return static_cast<WordId>(kLaneSlots + vgpr * 64 + lane);
}

constexpr WordId vgpr_word(int reg) {
    return reg >= 0 && reg < 256 ? static_cast<WordId>(kVgprWords + reg) : kUnknownWord;
}
// The word a scalar operand number names (OperandKind::SGPR and the register numbers of Special).
constexpr WordId scalar_word(int number) {
    return number >= 0 && number < kSccWord ? static_cast<WordId>(number) : kUnknownWord;
}

constexpr int slot_lane(WordId slot) {
    return (slot - kLaneSlots) % 64;
}
// The VGPR a lane slot is a lane of.
constexpr WordId slot_vgpr(WordId slot) {
    return static_cast<WordId>(kVgprWords + (slot - kLaneSlots) / 64);
}

// `vgpr` by its own word.
constexpr WordId vgpr_half(WordId vgpr, int half) {
    return static_cast<WordId>(kVgprHalves + (vgpr - kVgprWords) * 2 + half);
}
constexpr WordId half_vgpr(WordId half) {
    return static_cast<WordId>(kVgprWords + (half - kVgprHalves) / 2);
}

// Word ids to dense indices, ascending, over the words a program mentions.
class StateWords {
public:
    StateWords() { index_.fill(kNoWord); }
    void mention(WordId word) {
        if (word < kWordIds)
            index_[word] = 0;
        else if (std::ranges::find(slots_, word) == slots_.end())
            slots_.push_back(word);
    }
    // Whether a slot or a half has been mentioned.
    bool has_slot(WordId word) const { return std::ranges::find(slots_, word) != slots_.end(); }
    void seal();   // after the last mention: assigns the indices

    size_t size() const { return words_.size(); }
    WordId word(size_t index) const { return words_[index]; }
    // kNoWord for a word the program does not name.
    uint16_t index(WordId word) const {
        if (word < kWordIds) return index_[word];
        const auto found = std::lower_bound(words_.begin(), words_.end(), word);
        return found == words_.end() || *found != word
                   ? kNoWord
                   : static_cast<uint16_t>(found - words_.begin());
    }
    // The slots a program reads and the halves it writes, ascending. Known before the steps are built, so that a write can
    // name every slot it changes.
    std::span<const WordId> slots() const { return slots_; }

private:
    std::array<uint16_t, kWordIds> index_{};
    std::vector<WordId> words_, slots_;
};

inline void StateWords::seal() {
    words_.clear();
    for (WordId word = 0; word < kWordIds; ++word) {
        if (index_[word] == kNoWord) continue;
        index_[word] = static_cast<uint16_t>(words_.size());
        words_.push_back(word);
    }
    std::ranges::sort(slots_);
    words_.insert(words_.end(), slots_.begin(), slots_.end());
}

}   // namespace prosper::gpu::ir::analysis
