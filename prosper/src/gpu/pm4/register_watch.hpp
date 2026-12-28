// register_watch.hpp -- PROSPER_REGWATCH: a log line for every write to the registers it lists.
#pragma once

#include "gpu/pm4/pm4_decode.hpp"

#include <cstdint>

namespace prosper::gpu {

// `values`/`count` describe a direct write of several registers; a watched offset inside it reports the
// word that landed on it.
void reg_watch_report(RegClass reg_class, uint32_t offset, uint32_t value, uint32_t count,
                      const uint32_t* values, const char* path, uint64_t command_order);

}   // namespace prosper::gpu
