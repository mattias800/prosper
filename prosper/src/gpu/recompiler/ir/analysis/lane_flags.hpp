#pragma once
// A bool kept in a VGPR says which lanes ran a branch: `if (flag != 0) {...}` leaves flag = 0 in the
// lanes that did not, so a later test of the flag, or of `flag & x`, selects only lanes that did. No
// relation between lane masks shows that; this follows the zeroes.
#include "gpu/recompiler/ir/analysis/lane_sets.hpp"
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace prosper::gpu::ir::analysis {

// {inner, outer}: subset relations that `lanes` does not have yet. The outer name is the instance
// that is current where the inner one is defined.
std::vector<std::pair<LaneSet, LaneSet>> flag_subsets(const cfg::GuestCfg& cfg,
                                                      std::span<const Rdna2Inst> ins,
                                                      const cfg::ExecValues& values,
                                                      const LaneSets& lanes, uint32_t wave_size);

}   // namespace prosper::gpu::ir::analysis
