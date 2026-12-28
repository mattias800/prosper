// Pages of a partially resident texture that the guest reserved and never backed.
#pragma once
#include <cstdint>
#include <utility>
#include <vector>

namespace prosper {

// The address space [base, base + size) was reserved without memory behind it. Where a PRT aperture
// covers it, the pages become readable zeros: that is what the GPU reads from them on a console,
// while prosper's reader is the host. A write still faults.
void prt_range_reserved(uint64_t base, uint64_t size);
// An aperture was set. Ranges reserved before it are treated the same way.
void prt_aperture_set(int index, uint64_t base, uint64_t size);

// Calls `protect` for each reserved range inside [base, base + size), under the lock of the mapping
// list, so that none is committed in between, and returns those it accepted (hle_kernel_mem.cpp).
std::vector<std::pair<uint64_t, uint64_t>>
protect_reserved_parts_in(uint64_t base, uint64_t size,
                          bool (*protect)(uint64_t base, uint64_t size));

}   // namespace prosper
