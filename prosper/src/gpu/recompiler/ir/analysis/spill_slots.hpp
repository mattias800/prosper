// spill_slots.hpp -- which spill slots a program names (state_words.hpp: kLaneSlots, kAddtidSlots).
#pragma once

#include "gpu/recompiler/ir/analysis/state_words.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

// The lane a v_readlane_b32 or v_writelane_b32 names when it is a constant within the wave, or -1.
int constant_lane(const Rdna2Inst& in, uint32_t wave_size);

// ds_write_addtid_b32 or ds_read_addtid_b32 on LDS.
bool is_addtid(const Rdna2Inst& in);

// Per instruction, the slot an is_addtid() one names: its first lane's address, M0 plus the
// instruction's offset. kUnknownWord where M0 is not one constant on every path, and for every
// other instruction. Empty when the program has none.
std::vector<WordId> addtid_slots(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins);

}   // namespace prosper::gpu::ir::analysis
