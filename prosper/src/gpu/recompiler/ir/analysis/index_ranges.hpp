// index_ranges.hpp -- which registers a v_movrels / v_movreld can select: the values M0 can have
// there, read from the instructions that computed it.
//
// Guest compilers index a small array of VGPRs in two ways, and both bound the index: a loop runs
// while `counter < count` holds in a lane, or a waterfall takes the index with v_readfirstlane from
// a VGPR that only ever receives small constants. Without the bound such a read depends on every
// register of the program, most of which nothing wrote.
//
// A range is about the lanes the instruction works on. It says nothing when EXEC is empty, where
// the instruction has no effect.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <map>
#include <span>

namespace prosper::gpu::ir::cfg {
struct GuestCfg;
}

namespace prosper::gpu::ir::analysis {

class WordFacts;

struct IndexRange {
    uint32_t first = 0, last = UINT32_MAX;   // inclusive
    bool operator==(const IndexRange&) const = default;
};
using IndexRanges = std::map<uint32_t, IndexRange>;   // by pc

// The M0 of every relative VGPR access whose selected registers all exist: below 256 and, when it is
// not 0, below `allocated_vgprs`. The rest are left out.
IndexRanges relative_index_ranges(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                                  const WordFacts& facts, uint32_t allocated_vgprs = 0);

}   // namespace prosper::gpu::ir::analysis
