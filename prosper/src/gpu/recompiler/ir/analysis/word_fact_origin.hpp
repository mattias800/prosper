// word_fact_origin.hpp -- names where a fact went bad, for reading the census.
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <cstdint>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace prosper::gpu::ir::analysis {

uint32_t block_of(const cfg::GuestCfg& cfg, uint32_t inst);

// Walks backwards from what `inst` reads (or, `after` it, finds) in `word` (kNoWord: its sources) to the first input whose
// validity is above `wanted`: "launch v3", "row 412 s_getreg_b32", or "join 96 v3" when every
// predecessor is good and only their join is not. The pcs passed on the way follow in brackets.
std::string fact_origin(const WordFacts& facts, const cfg::GuestCfg& cfg,
                        std::span<const Rdna2Inst> ins, uint32_t inst, bool after, WordId word,
                        Validity wanted);

std::string word_name(WordId word);

// A word some tool wants explained: what is known of it before the instruction at `pc`, and if it is
// not Defined there, why. Empty except in `shader_inspect --why-word`.
struct WordQuestion {
    uint32_t pc = 0;
    WordId word = kNoWord;
};
std::vector<WordQuestion>& word_questions();
// Prints a `why-word` line on stderr for each question about an instruction of `ins`.
void answer_word_questions(const WordFacts& facts, const cfg::GuestCfg& cfg,
                           std::span<const Rdna2Inst> ins);
// The same while `facts` is being solved and has a new entry for `block`: prints `why-first` for a
// question not in `told` whose word is no longer Defined. A loop that loses one word soon loses all
// that depend on it, and the finished facts only lead around it; here the cause is still alone.
void answer_first_loss(const WordFacts& facts, const cfg::GuestCfg& cfg,
                       std::span<const Rdna2Inst> ins, uint32_t block, std::set<size_t>& told);

}   // namespace prosper::gpu::ir::analysis
