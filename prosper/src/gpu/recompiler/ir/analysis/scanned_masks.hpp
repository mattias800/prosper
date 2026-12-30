// scanned_masks.hpp -- v_readlane_b32 of the first lane of a saved mask that is known to have one.
//
// A loop that serves the lanes of a mask M one at a time turns every lane on for the work, so EXEC
// does not say whose registers it reads:
//   head: s_ff1_i32_b64 L, M; v_readlane_b32 S, V, L; ...; s_bitset0_b64 M, L;
//         s_cmp_lg_u64 M, 0; s_cbranch_scc1 head
// known_lanes.hpp has the scan of EXEC itself.
#pragma once

#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <span>

namespace prosper::gpu::ir::analysis {

// Whether the mask `value` has a lane on whenever `block` runs: it is the launch's EXEC, every way there
// passes a branch that tested it, or it is a loop's mask and each way into the loop does.
bool mask_has_lane(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                   const cfg::ExecValues& values, uint32_t value, uint32_t block,
                   uint32_t wave_size);

// The mask whose first lane the v_readlane_b32 at `inst` reads, where it has one. kNone where that
// is not shown.
uint32_t scanned_mask_operand(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                              const cfg::ExecValues& values, uint32_t inst, uint32_t wave_size);

}   // namespace prosper::gpu::ir::analysis
