// rdna2_whole_quad_masks.hpp -- s_wqm_b64/b32 on a lane mask: every lane of a quad is on when one of
// its lanes is (ISA 70648 12.3).
//
// A quad is four consecutive lanes of the wave. In a pixel shader these are the pixels of a 2x2
// block, so the host's own quad operations answer; compute asks the ballot of a native wave. Portable
// compute sees one lane here: such a program is refused with kWqmNeedsTheOtherLanes and compiled again
// through the dispatcher, whose common phase exchanges the lanes (PacketWqmService).
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>

namespace prosper::gpu {

inline constexpr const char* kWqmNeedsTheOtherLanes = "wqm-needs-the-other-lanes";

struct SpirvCompute;
struct RegState;

// The mask that s_wqm leaves of `mask`, the lanes of operand `source`; the same id where its quads are
// known to be whole. 0 with the reject reason set: no answer here.
uint32_t whole_quad_mask(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, uint32_t mask);

}   // namespace prosper::gpu
