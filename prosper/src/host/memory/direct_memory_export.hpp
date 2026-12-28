#pragma once

#include <cstdint>
#include <vector>

namespace prosper::host {

// Guest direct memory as the GPU driver can import it: a dma-buf over the pages of the backing
// file, made with Linux's udmabuf. The driver then reads and writes the guest's own pages.
//
// An export holds its pages for as long as it is open, so those pages must stay the file's pages.
// zero_direct_memory is therefore the one way to hand physical memory to a new tenant: it clears
// exported pages in place and gives the others back to the system.

constexpr uint64_t kDirectMemoryExportStep = 64ull << 20;

// Physical address of [addr, addr+bytes) when all of it is direct memory in one physical run.
bool guest_range_in_direct_memory(uint64_t addr, uint64_t bytes, uint64_t& phys);

// Every guest view of direct memory, ordered by address; neighbours that are one physical run are one
// entry. Empty when the views are not all known.
struct DirectMemoryRun {
    uint64_t addr = 0, bytes = 0, phys = 0;
    bool operator==(const DirectMemoryRun&) const = default;
};
std::vector<DirectMemoryRun> direct_memory_runs();

// Whether this machine lets the process export direct memory; says why not on the first call.
bool direct_memory_export_available();

// A new dma-buf file descriptor for physical [phys, phys+bytes), or -1. Both must be multiples of
// kDirectMemoryExportStep, except that the range may end where the backing ends (page-aligned).
int export_direct_memory(uint64_t phys, uint64_t bytes);
// For an export no driver took over; -1 is allowed.
void close_direct_memory_export(int fd);

// Physical [phys, phys+bytes) of the backing file `fd` reads zero from now on.
void zero_direct_memory(int fd, uint64_t phys, uint64_t bytes);

}   // namespace prosper::host
