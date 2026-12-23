// Makes a failing program small, and names what is left.
#pragma once

#include "target.hpp"

#include <string>

namespace prosper::shader_fuzz {

// The smallest program this finds for which `harness` still returns the same verdict on `target`. It
// drops instructions and whole branches, then replaces operands by constants, as long as either helps.
Program shrink(Program program, const Harness& harness, Target target, Verdict verdict);

// The instruction names in order, without operands: programs with the same shape usually show the same
// defect, whatever registers the seed chose.
std::string shape(const Program& program);

}   // namespace prosper::shader_fuzz
