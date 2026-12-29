// Barrier-separated compute phase recognition; private to the recompiler.
#pragma once
#include <cstddef>
#include <vector>

namespace prosper::gpu {
struct Rdna2Inst;

struct BarrierPhasedCompute {
    size_t guard_index = 0;
    size_t end_index = 0;
    std::vector<size_t> barriers;
    bool guarded = false;
    bool found = false;
};

bool terminal_guard_scc_is_workgroup_uniform(const std::vector<Rdna2Inst>& ins, size_t guard_index);
// Moves a barrier that stands first behind a forward conditional branch to before that branch, so that
// every wave reaches it whatever it decides. RE Engine's merged meshes skip their last barrier together
// with the block it opens, on a condition read from memory. Waves that agree see no difference: they
// all wait, or one more wait changes nothing. Waves that disagree wait for each other at the branch
// instead of in the block. Returns how many were moved.
size_t hoist_skipped_barriers(std::vector<Rdna2Inst>& ins);
BarrierPhasedCompute analyze_barrier_phased_compute(const std::vector<Rdna2Inst>& ins);
}  // namespace prosper::gpu
