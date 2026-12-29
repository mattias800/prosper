// known_lanes.hpp -- which lanes, by number, a lane mask is known to hold, and which operand of
// v_readlane_b32 is known to name a lane of EXEC.
//
// Compilers let one lane act for the wave and broadcast its result: "EXEC & 1", then v_readlane of
// lane 0; the lane whose thread has X = 0; or the first or last lane of EXEC, found with s_ff1 or s_flbit. The subset order of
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

// The number of the first lane that is on, or -1 where that is not known.
int first_lane_of(const KnownLanes& known);

// What a compute launch's v0, the thread's X in its group, says about the lane it is in.
struct LaneNumberInV0 {
    uint32_t modulo = 0;   // v0 and the lane's number agree modulo this; 0: nothing is known
    bool exact = false;   // v0 is always below `modulo`
    bool operator==(const LaneNumberInV0&) const = default;
};
LaneNumberInV0 lane_number_in_v0(uint32_t local_x, uint32_t local_y, uint32_t local_z,
                                 uint32_t wave_size);

// Per ExecValue id. `full`: the values that enable every lane of the wave. `v0`: at the entry.
std::vector<KnownLanes> known_lanes(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                                    const cfg::ExecValues& values,
                                    const std::vector<bool>& full, uint32_t wave_size,
                                    LaneNumberInV0 v0 = {});

// The instruction that made the SCC which holds before `end`, in `block` or one past its last:
// searched up the block and the blocks that have one way in. Its index, or kNone.
uint32_t last_scc_writer(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins, uint32_t block,
                         uint32_t end);

// The s_ff1_i32 (of the wave's size) that made the lane operand of the v_readlane_b32 at `inst`.
uint32_t first_lane_scan(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins, uint32_t inst,
                         uint32_t wave_size);

// The v_readlane_b32 at `inst` reads the first or the last lane of EXEC, provided one is on: its
// lane operand was computed from the EXEC value returned. kNone where that is not shown.
uint32_t exec_lane_operand(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                           const cfg::ExecValues& values, uint32_t inst, uint32_t wave_size);

}   // namespace prosper::gpu::ir::analysis
