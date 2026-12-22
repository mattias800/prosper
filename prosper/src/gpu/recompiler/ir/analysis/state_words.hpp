// state_words.hpp -- the state words the analysis tracks, and a dense index over the ones a
// program names.
#pragma once

#include <array>
#include <cstdint>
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

constexpr WordId vgpr_word(int reg) {
    return reg >= 0 && reg < 256 ? static_cast<WordId>(kVgprWords + reg) : kUnknownWord;
}
// The word a scalar operand number names (OperandKind::SGPR and the register numbers of Special).
constexpr WordId scalar_word(int number) {
    return number >= 0 && number < kSccWord ? static_cast<WordId>(number) : kUnknownWord;
}

// Word ids to dense indices, ascending, over the words a program mentions.
class StateWords {
public:
    StateWords() { index_.fill(kNoWord); }
    void mention(WordId word) { index_[word] = 0; }
    void seal();   // after the last mention: assigns the indices

    size_t size() const { return words_.size(); }
    WordId word(size_t index) const { return words_[index]; }
    // kNoWord for a word the program does not name.
    uint16_t index(WordId word) const { return word < kWordIds ? index_[word] : kNoWord; }

private:
    std::array<uint16_t, kWordIds> index_{};
    std::vector<WordId> words_;
};

inline void StateWords::seal() {
    words_.clear();
    for (WordId word = 0; word < kWordIds; ++word) {
        if (index_[word] == kNoWord) continue;
        index_[word] = static_cast<uint16_t>(words_.size());
        words_.push_back(word);
    }
}

}   // namespace prosper::gpu::ir::analysis
