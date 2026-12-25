// rdna2_proved_words.hpp -- lets the vector word marks learn from the validity analysis.
//
// The marks (rdna2_vector_word_marks.hpp) follow the program once, in emission order, and forget:
// at a merge they keep what both sides agree on, at a loop header they assume and check later. The
// analysis (ir/analysis/emission_facts.hpp) solves the whole control flow. While its answers are
// available, a word it proves loses the marks' doubt just before it is read, so no rule about marks
// has to exist for every way a compiler can move a value.
#pragma once

#include <set>

namespace prosper::gpu {
struct Rdna2Inst;
struct RegState;
struct SpirvCompute;

// Call before `in` is emitted. For each marked VGPR `in` reads whose lanes in EXEC the analysis
// proves, the mark becomes just that: known in this EXEC, on no assumption.
void refresh_proved_words(const SpirvCompute& b, RegState& rs, const Rdna2Inst& in);

// The VGPRs `in` reads whose lanes it reads (those in EXEC, or any for a lane read) hold the guest's word or, at worst, what a register holds
// that was never loaded. Empty while the analysis is not available.
std::set<int> arbitrary_at_worst(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in);

}   // namespace prosper::gpu
