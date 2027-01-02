// Current scalar generations may retain a vector producer's existing EXEC-scoped proof.
#pragma once

#include "gpu/recompiler/loop_roots.hpp"
#include <cstdint>
#include <set>
#include <vector>

namespace prosper::gpu {
struct Rdna2Inst;
struct RegState;
struct ScalarSourceMarks;
struct SpirvCompute;

const ScalarSourceMarks* current_scalar_exec_scope(const RegState& rs, int reg);
bool scalar_scope_first_lane_agrees(const SpirvCompute& b, const RegState& rs,
                                    const Rdna2Inst& read);
bool scalar_scope_local_index_waterfall(const SpirvCompute& b, const Rdna2Inst& read);
void record_scalar_exec_scope(RegState& rs, const Rdna2Inst& in, int reg, bool ballot,
                              const ScalarSourceMarks& source, bool first_agrees = false,
                              bool local_index = false, bool broadcast = false);
// Gives a word held in `rs`, and marked missing, the view "known while the current EXEC enables a
// lane". The caller has the proof.
void scope_scalar_to_exec(RegState& rs, int reg);

// What two edges know about a scalar word that at least one of them holds marked. The word is known
// behind the join while an EXEC that lies within every owner enables a lane.
struct ScalarScopeJoin {
    int reg = 0;
    std::vector<uint32_t> owners;
    LoopRoots roots;   // loop assumptions behind the word inside its owners
};
// This edge's part for `reg`; false when the word is marked and nothing says where it is known.
bool add_scalar_scope_edge(const RegState& rs, int reg, bool marked, ScalarScopeJoin& join);
// After the word's phi, its merged marks and the merged EXEC are in `rs`.
void publish_scalar_scope_join(RegState& rs, const ScalarScopeJoin& join);
} // namespace prosper::gpu
