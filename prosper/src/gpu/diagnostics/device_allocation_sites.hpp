// device_allocation_sites.hpp -- who asks the driver for new device memory, how often, and how long the
// driver takes. The exit report `[device-memory]` answers the `device-memory-churn` alarm: once a title
// is warm, every line with many allocations is memory that a pool or a cache should have kept.
#pragma once
#include <chrono>
#include <cstdint>
#include <source_location>
#include <vector>

namespace prosper::gpu {

void note_device_alloc_site(const std::source_location& where, uint64_t bytes,
                            std::chrono::nanoseconds took);

struct DeviceAllocationSite {
    const char* file = "";
    uint32_t line = 0;
    uint64_t allocations = 0, bytes = 0, nanoseconds = 0, longest_ns = 0;
};
// The sites that took the longest, worst first.
std::vector<DeviceAllocationSite> device_allocation_sites();

}   // namespace prosper::gpu
