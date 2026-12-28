// dispatch_blocks.cpp -- see dispatch_blocks.hpp and AGENTS.md.
#include "gpu/recompiler/ir/cfg/dispatch_blocks.hpp"

#include <algorithm>

namespace prosper::gpu::ir::cfg {

DispatchBlocks dispatch_blocks(const GuestCfg& cfg) {
    DispatchBlocks out;
    out.successors.resize(cfg.blocks.size());
    for (size_t b = 0; b < cfg.blocks.size(); ++b) {
        const GuestBlock& block = cfg.blocks[b];
        out.starts.push_back(block.pc);
        auto& edges = out.successors[b];
        auto add = [&](uint32_t successor) {
            if (successor != kNone && std::find(edges.begin(), edges.end(), successor) == edges.end())
                edges.push_back(successor);
        };
        if (block.term == Terminator::Branch || terminator_is_conditional(block.term))
            add(block.succ[1]);
        if (block.term != Terminator::Branch) add(block.succ[0]);
    }
    return out;
}

}   // namespace prosper::gpu::ir::cfg
