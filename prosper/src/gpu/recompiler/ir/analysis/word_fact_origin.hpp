// word_fact_origin.hpp -- names where a fact went bad, for reading the census.
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace prosper::gpu::ir::analysis {

uint32_t block_of(const cfg::GuestCfg& cfg, uint32_t inst);

// Walks backwards from what `inst` reads (or, `after` it, finds) in `word` (kNoWord: its sources) to the first input whose
// validity is above `wanted`: "launch v3", "row 412 s_getreg_b32", or "join 96 v3" when every
// predecessor is good and only their join is not. The pcs passed on the way follow in brackets.
std::string fact_origin(const WordFacts& facts, const cfg::GuestCfg& cfg,
                        std::span<const Rdna2Inst> ins, uint32_t inst, bool after, WordId word,
                        Validity wanted);

std::string word_name(WordId word);

}   // namespace prosper::gpu::ir::analysis
