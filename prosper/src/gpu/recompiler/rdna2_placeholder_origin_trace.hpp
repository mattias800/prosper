// Typed backward root slice for diagnostics and the ADR 0038 admission boundary.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"
#include <vector>
#include <set>
#include <cstdint>
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"

namespace prosper::gpu::detail {
struct PlaceholderOriginTrace {
    const PlaceholderOriginProgram& program;
    ir::cfg::GuestCfg cfg;
    std::vector<std::vector<uint32_t>> predecessors;
    std::vector<bool> full_exec;
    std::set<int> writelane_destinations;
    // Every DS access is an ADDTID spill or reload, and no two of their offsets share memory.
    bool addtid_spills_only = false;
    explicit PlaceholderOriginTrace(const PlaceholderOriginProgram&);
    bool writes(const Rdna2Inst&, PlaceholderWord) const;
    std::set<int> image_addresses(const Rdna2Inst&) const;
    std::vector<PlaceholderWord> sources(const Rdna2Inst&, PlaceholderWord) const;
    PlaceholderRoots entry(PlaceholderWord) const;
    // Lanes::Active leaves out what a vector write keeps in the lanes EXEC excludes: the roots of what
    // the instructions computed, not of a lane that a later, wider EXEC might read.
    enum class Lanes { All, Active };
    PlaceholderRoots before(uint32_t pc, const std::vector<PlaceholderWord>&,
                            uint32_t work_limit = 1000000, Lanes lanes = Lanes::All) const;
};
} // namespace prosper::gpu::detail
