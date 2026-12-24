#pragma once
#include <cstdint>
namespace prosper::gpu {
struct SpirvCompute;
struct RegState;
struct Rdna2Inst;
namespace ir {
// Whether the V_READFIRSTLANE_B32 at `pc` gets a value from a lane of the wave's EXEC, whichever
// lane asks: the first one's, or the wave minimum.
bool native_fragment_takes_first_lane(const SpirvCompute&, uint32_t pc);
uint32_t native_fragment_readfirst(SpirvCompute&, const RegState&, const Rdna2Inst&, uint32_t);
}
} // namespace prosper::gpu
