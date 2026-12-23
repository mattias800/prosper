// The list of wrong values that are known and not fixed yet (known_failures.txt).
//
//   == <name>
//   targets: <target>=<verdict> ...
//   seeds: <seed>/<target> ...           seeds of the ctest's range that fail this way (optional)
//   every: <detail>                      any failure with this detail is this one, whatever the program
//   # free text
//   <program>
#pragma once

#include "target.hpp"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace prosper::shader_fuzz {

struct Known {
    std::string name;
    std::map<Target, Verdict> verdicts;
    std::vector<std::pair<uint32_t, Target>> seeds;
    std::string every;
    Program program;
};

bool read_known(std::string_view text, std::vector<Known>& out, std::string& error);

// The entry that fails on `target` and has the detail of `outcome` or a program with the shape of
// `program`; "" if there is none.
std::string known_name(const std::vector<Known>& known, const Program& program, Target target,
                       const Outcome& outcome);

}   // namespace prosper::shader_fuzz
