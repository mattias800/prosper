// The same program for a wave of 32 lanes: a lane mask is one word there.
#pragma once

#include "program.hpp"

namespace prosper::shader_fuzz {

// Every 64-bit scalar instruction becomes its 32-bit form on the first register of each pair, so a mask
// stays where it was. What then reads the second register reads EXEC_LO or VCC_LO, or, for any other
// pair, a word nobody wrote: such a program has no answer.
Program wave32_form(const Program& program);

}   // namespace prosper::shader_fuzz
