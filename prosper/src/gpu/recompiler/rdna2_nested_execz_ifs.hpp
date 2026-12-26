#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <unordered_set>
#include <vector>

namespace prosper::gpu {
// Wave64. The S_CBRANCH_EXECZ that may be dropped in addition to `safe`, because running the block they
// guard with no active lane changes nothing that is read behind it. Unlike safe_execz_branches() the
// block may hold further ifs of the same kind, with the EXEC saves and scalar constants they need.
//
// A dropped branch runs its block every time, so this is for a program that is refused otherwise.
std::unordered_set<uint32_t> nested_execz_ifs(const std::vector<Rdna2Inst>& ins,
                                              const std::unordered_set<uint32_t>& safe);

bool has_nested_execz_ifs(const uint32_t* code, size_t dwords);

// Whether nothing reads the SCC that arrives at `pc`.
bool scc_dead_at_exit(const std::vector<Rdna2Inst>& ins, uint32_t pc);
}   // namespace prosper::gpu
