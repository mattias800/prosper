// branch_conditions.hpp -- what the validity analysis says about each condition a program branches on.
//
// Every answer of WordFacts assumes that prosper takes the path hardware takes. That holds where
// each condition is Defined. An Arbitrary one is a choice the program made for hardware too, so it
// holds only where the reader of that choice allows it; a Hard one breaks the assumption for
// everything the branch reaches. The census counts them (IR_CONTROL_FLOW_PLAN step 9 rests on it).
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <cstdint>
#include <vector>

namespace prosper::gpu::ir::analysis {

struct BranchCondition {
    uint32_t inst = 0, pc = 0;   // the branch
    WordId word = kNoWord;   // kSccWord, kVccWord (both halves in Wave64) or kExecWord
    Validity validity = Validity::Hard;   // over every lane: the whole wave takes one path
};

// The conditional branches of the reachable blocks, in pc order.
std::vector<BranchCondition> branch_conditions(const cfg::GuestCfg& cfg,
                                               std::span<const Rdna2Inst> ins,
                                               const WordFacts& facts, uint32_t wave_size);

}   // namespace prosper::gpu::ir::analysis
