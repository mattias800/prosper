#pragma once

#include "gpu/recompiler/loop_roots.hpp"
#include <cstdint>
#include <optional>
#include <set>

namespace prosper::gpu {
struct Rdna2Inst;
struct RegState;
struct ScalarSourceMarks;

using PredicateRootReader = const LoopRoots& (*)(const RegState&, const ScalarSourceMarks&,
                                                          uint32_t);

// Refine an already admitted predicate's root observations, never its definedness.
// The legacy reader supplies each actual word's current-EXEC dependencies before
// combining operands can lose their distinct owners. Unsupported forms return nullopt.
std::optional<LoopRoots> predicate_operand_roots(const RegState& rs, const Rdna2Inst& in,
                                                          PredicateRootReader read_roots);
// For a plain compare: the loop assumptions that its source words owe for the lanes of the current
// EXEC, if every one of those words is defined in all of these lanes. Each word is asked by itself,
// so they need not have been written under the same EXEC.
std::optional<LoopRoots> roots_of_words_defined_in_exec(const RegState& rs,
                                                                 const Rdna2Inst& in);
} // namespace prosper::gpu
