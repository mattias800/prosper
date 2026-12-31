// device_allocation_sites.hpp -- who asks the driver for new device memory, how often, and how long the
// driver takes. The exit report `[device-memory]` answers the `device-memory-churn` alarm: once a title
// is warm, every line with many allocations is memory that a pool or a cache should have kept.
//
// It also knows what each site still holds. `[gpu-mem] held by` lines name the largest holders when a
// heap is nearly full, when an allocation fails, and at exit: a leak is the line that keeps growing.
#pragma once
#include <chrono>
#include <cstdint>
#include <source_location>
#include <vector>

namespace prosper::gpu {

void note_device_alloc_site(const std::source_location& where, uint64_t memory, uint64_t bytes,
                            std::chrono::nanoseconds took);
// Memory that `where` gets without asking the driver, from a pool or from another site, and memory that
// whoever has it gives back.
void note_device_memory_taken(const std::source_location& where, uint64_t memory, uint64_t bytes);
void note_device_memory_returned(uint64_t memory);

struct DeviceAllocationSite {
    const char* file = "";
    uint32_t line = 0;
    uint64_t allocations = 0, bytes = 0, nanoseconds = 0, longest_ns = 0;
    uint64_t held = 0, held_bytes = 0, most_held_bytes = 0;
};
// The sites that took the longest, worst first.
std::vector<DeviceAllocationSite> device_allocation_sites();
// Prints the sites that hold the most.
void report_device_memory_holders(const char* why);

}   // namespace prosper::gpu
