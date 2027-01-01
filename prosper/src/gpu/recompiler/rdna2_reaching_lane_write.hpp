// rdna2_reaching_lane_write.hpp -- may a lane of a VGPR still hold what V_WRITELANE_B32 put there?
#pragma once

#include <cstdint>
#include <vector>

namespace prosper::gpu {
struct Rdna2Inst;
namespace ir::cfg {
struct ExecValues;
struct GuestCfg;
}   // namespace ir::cfg

// The first V_WRITELANE of `reg` found walking back from `pc`, through writes that may have left lanes
// alone; UINT32_MAX when none reaches it. Prosper keeps such a lane apart from the register's SSA word
// (RegState::vgpr_lane_slots), so a lane no later write covered does not hold the guest's value.
// A write under the EXEC that `pc` runs with, or under one that `masks` proves to be at least that,
// covered every lane read there. Ninja Gaiden 4's materials spill into a register, compute with it in
// whole quads (s_wqm_b64) and export it after they restored the EXEC the wave started with.
// Not to be asked of a register whose lanes the module keeps whole (rdna2_whole_lane_vgprs.hpp).
// `predecessors`: for each instruction of `program`, the ones that may run right before it.
// `cfg` and `masks` are of the same program.
uint32_t reaching_lane_write(const std::vector<Rdna2Inst>& program,
                             const std::vector<std::vector<uint32_t>>& predecessors,
                             const ir::cfg::GuestCfg& cfg, const ir::cfg::ExecValues& masks,
                             uint32_t pc, int reg);
}   // namespace prosper::gpu
