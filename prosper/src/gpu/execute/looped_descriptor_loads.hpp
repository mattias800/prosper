// looped_descriptor_loads.hpp -- T# loads whose table index another pass of their loop changes.
//
// The descriptor fold walks a program once, so of a loop it sees the first pass. An index that it knows
// there is right for that pass only: Requiem's lights each name a shadow map, or -1 for none, and a
// first light without one made the fold bind an empty texture for all of them.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <vector>

namespace prosper::gpu {

// The pcs, ascending, of the scalar loads of eight dwords inside a loop whose register offset may
// differ between two passes. Memory is taken to hold still: an offset loaded through an address that
// no pass changes does not count.
std::vector<uint32_t> looped_descriptor_loads(const std::vector<Rdna2Inst>& program);

}   // namespace prosper::gpu
