#pragma once
#include <cstdint>
namespace prosper::gpu {
struct SpirvCompute;
struct RegState;
struct Rdna2Inst;
namespace ir {
// Whether native compute gives V_READFIRSTLANE_B32 at `pc` the first active lane's value: the module
// and its waterfalls decide it, not the values.
bool native_compute_takes_first_lane(const SpirvCompute& b, uint32_t pc);
// V_READFIRSTLANE_B32 where the host subgroup is exactly the guest wave of a compute shell: `source`
// of the lowest lane guest EXEC holds, of lane 0 when it holds none. 0 where the caller has to keep
// this lane's own value: without such a subgroup, and in a waterfall loop the structured emitters
// run once (LinearizedWaterfalls).
uint32_t native_compute_readfirst(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                                  uint32_t source);
}   // namespace ir
}   // namespace prosper::gpu
