// Random programs: nested structured control flow around instructions that move masks, their scalar
// halves, SCC and lanes about. The same seed gives the same program on every host.
#pragma once

#include "program.hpp"

namespace prosper::shader_fuzz {

// The body of one program; with_frame adds the lane number and the output. v3 collects the result.
Program generate(uint32_t seed);

}   // namespace prosper::shader_fuzz
