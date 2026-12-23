// rdna2_lane_agreement.hpp -- which vector registers hold one value in every active lane.
//
// The question behind V_READFIRSTLANE_B32 where the emitter has no wave to ask: the lane's own
// value is the first active lane's value exactly when the active lanes agree. Facts are stated for
// the guest wave, over the lane sets of ir/analysis, so a proof does not depend on how a program
// was emitted. Plain data: building it allocates no SPIR-V id.
#pragma once

#include "gpu/recompiler/ir/analysis/lane_sets.hpp"
#include "gpu/recompiler/ir/analysis/steps.hpp"
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu {

class LaneAgreement {
public:
    // `ins` must outlive this. `entry_full`: every lane the region is entered with is active.
    LaneAgreement(std::span<const Rdna2Inst> ins, uint32_t wave_size, bool entry_full);

    // The lanes active at the instruction at `pc` hold one value in `vgpr`. Says nothing about a
    // wave whose EXEC is empty there, where V_READFIRSTLANE_B32 takes lane 0.
    bool active_lanes_agree(uint32_t pc, int vgpr) const;

private:
    // Per state word, the lane set in which all lanes hold one value. A scalar word always has one.
    using State = std::vector<ir::analysis::LaneSet>;
    void solve();
    State join(uint32_t block) const;
    void step(uint32_t inst, State& state) const;
    bool sources_agree(uint32_t inst, ir::analysis::LaneSet exec, const State& state) const;
    ir::analysis::LaneSet exec_before(uint32_t inst) const;

    std::span<const Rdna2Inst> ins_;
    ir::cfg::GuestCfg cfg_;
    ir::cfg::ExecValues values_;
    ir::analysis::LaneSets lanes_;
    ir::analysis::StepProgram program_;
    std::vector<State> entry_, exit_;   // per block; empty until it is reached
};

}   // namespace prosper::gpu
