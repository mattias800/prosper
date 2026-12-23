// CPU time this process has used so far, across all its threads.
#pragma once

#include <cstdint>

namespace prosper::host {

struct ProcessCpuTime {
    uint64_t user_ns = 0;
    uint64_t kernel_ns = 0;
};

// Returns 0, or a host errno and leaves `out` alone.
int read_process_cpu_time(ProcessCpuTime& out);

}  // namespace prosper::host
