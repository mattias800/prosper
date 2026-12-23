// rdna2_launch_word_lanes.hpp -- which lanes can still hold a VGPR's launch word (#5519).
//
// A vector write replaces the word only in the lanes of EXEC, so whether a later instruction reads
// the word depends on how the later EXEC relates to that one. A pixel program narrows EXEC for
// branches, restores saved copies, enters whole-quad mode and removes discarded lanes, all through
// 64-bit masks in SGPR pairs. This follows those masks.
#pragma once

#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <functional>
#include <vector>

namespace prosper::gpu {

// What one instruction does to the word.
struct LaunchWordAccess {
    bool reads = false;   // a source reads the register
    bool reads_other_lanes = false;   // that read can take a value from a lane outside EXEC
    bool quad_only = false;   // ... but only from the same quad (an implicit derivative)
    bool writes = false;   // it writes the register in every lane of EXEC
    bool keeps_old = false;   // the written lanes still depend on the old word
};

// Whether some lane can read the launch word. A MAY answer: a relation between two masks that is
// not proved counts as different lanes. Only the 64-bit mask forms are followed, so a Wave32
// program's narrowed writes prove nothing.
bool launch_word_is_read(const std::vector<Rdna2Inst>& instructions, const ir::cfg::GuestCfg& cfg,
                         const std::function<LaunchWordAccess(uint32_t)>& access);

}   // namespace prosper::gpu
