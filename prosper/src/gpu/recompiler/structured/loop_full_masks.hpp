// loop_full_masks.hpp -- which masks have every lane on at the header of a structured loop, on every
// turn.
//
// RegState::exec_narrowed and sreg_bool_narrowed say whether an instruction needs predication, and
// whether a restore of EXEC removes it. They describe the path walked so far, and at a loop header
// that is the preheader alone: a body that narrows EXEC, or clears lanes of a saved mask, and jumps
// back brings the narrower mask into the header phi. A false flag there drops the predication of
// everything above the narrowing from the second turn on.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <set>
#include <vector>

namespace prosper::gpu {
struct DivLoop;
struct RegState;
struct SpirvCompute;
}   // namespace prosper::gpu

namespace prosper::gpu::structured {

struct FullMasks {
    bool exec = false;
    std::set<int> saved;   // by first register
    bool operator==(const FullMasks&) const = default;
};

// Those of `preheader` that hold for the header of [header_pc, backedge_pc] on every turn. A second
// write of a saved mask and an unknown effect count as a narrowing, which costs a predicate that is
// always true.
FullMasks full_masks_at_header(const std::vector<Rdna2Inst>& ins, uint32_t header_pc,
                               uint32_t backedge_pc, const FullMasks& preheader,
                               bool one_word_masks);

// Around the emission of one loop: sets the flags for the header, and at the back edge refuses, with
// a diagnostic, a loop whose body left narrow what the header took for full.
class LoopNarrowing {
public:
    LoopNarrowing(const SpirvCompute& b, RegState& rs, const std::vector<Rdna2Inst>& ins,
                  const DivLoop& loop);
    bool holds(const SpirvCompute& b, const RegState& rs) const;

private:
    FullMasks full_;
    uint32_t header_pc_;
};

}   // namespace prosper::gpu::structured
