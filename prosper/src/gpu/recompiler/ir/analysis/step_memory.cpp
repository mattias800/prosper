// step_memory.cpp -- the steps of DS, MUBUF, MTBUF, MIMG, FLAT, VINTRP and EXP.
#include "gpu/recompiler/ir/analysis/step_builder.hpp"

namespace prosper::gpu::ir::analysis {

// Not described yet: fail closed.
void StepBuilder::memory(const Rdna2Inst&, const Rdna2InstructionEffects&) {
    unknown();
}

}   // namespace prosper::gpu::ir::analysis
