// known_lanes.hpp -- which lanes, by number, a lane mask is known to hold, and which operand of
// v_readlane_b32 is known to name a lane of EXEC.
//
// Compilers let one lane act for the wave and broadcast its result: "EXEC & 1", then v_readlane of
// lane 0; or the first or last lane of EXEC, found with s_ff1 or s_flbit. The subset order of
// lane_sets.hpp cannot say that the lane that is read is the lane that acted.
#pragma once

#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

struct KnownLanes {
    uint64_t on = 0, off = 0;   // one bit per lane; a lane in neither can be either
    bool operator==(const KnownLanes&) const = default;
};

// Per ExecValue id. `full`: the values that enable every lane of the wave.
std::vector<KnownLanes> known_lanes(std::span<const Rdna2Inst> ins, const cfg::ExecValues& values,
                                    const std::vector<bool>& full, uint32_t wave_size);

// The v_readlane_b32 at `inst` reads the first or the last lane of EXEC, provided one is on: its
// lane operand was computed from the EXEC value returned. kNone where that is not shown.
uint32_t exec_lane_operand(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                           const cfg::ExecValues& values, uint32_t inst, uint32_t wave_size);

}   // namespace prosper::gpu::ir::analysis
