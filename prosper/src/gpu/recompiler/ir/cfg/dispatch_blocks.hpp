// dispatch_blocks.hpp -- the CFG dispatcher's block list and successor relation, read from the
// GuestCfg that build_guest_cfg makes with SplitPolicy::split_at_services. The dispatcher numbers its
// cases by block (`starts`) and walks `successors` in its dataflow passes. Contract: AGENTS.md next
// to this file.
#pragma once

#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"

#include <cstdint>
#include <vector>

namespace prosper::gpu::ir::cfg {

struct DispatchBlocks {
    std::vector<uint32_t> starts;   // block start pcs, ascending; case k runs [starts[k], starts[k+1])
    // Per block: the taken successor, then the fall-through one, without repeats. A target past
    // s_endpgm has no edge (the per-case emission handles a proven early exit itself), and neither
    // has one inside an instruction.
    std::vector<std::vector<uint32_t>> successors;
};

DispatchBlocks dispatch_blocks(const GuestCfg& cfg);

}   // namespace prosper::gpu::ir::cfg
