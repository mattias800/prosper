// The second executor: this machine's GPU, through the renderer's live compute path. Compute with a
// native 64-lane subgroup only.
#pragma once

#include "target.hpp"

#include <string>

namespace prosper::shader_fuzz {

bool open_gpu(std::string& error);   // false when the device cannot run a 64-lane compute subgroup
Execution execute_on_gpu(const Words& module, Target target);

}   // namespace prosper::shader_fuzz
