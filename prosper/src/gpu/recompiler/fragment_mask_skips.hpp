// fragment_mask_skips.hpp -- which SCC branches of a pixel shader skip nothing a lane could show.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu {

// `ins` is the program up to its first end, `code` all of it. `ins[test]` puts a lane mask in SCC and
// `ins[branch]` leaves when that mask is empty. True when the program ends at its target without
// another branch, and every export and store on both ways runs under an EXEC that is empty whenever
// the mask is. Such a branch is an optimization and may be dropped: the exports it would have skipped
// then discard every lane.
bool mask_branch_skips_only_dead_lanes(const std::vector<Rdna2Inst>& ins,
                                       std::span<const uint32_t> code, size_t test, size_t branch,
                                       bool wave32);

}   // namespace prosper::gpu
