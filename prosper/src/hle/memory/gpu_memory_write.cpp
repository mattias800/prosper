// Device writes into direct memory, over as many neighbouring guest mappings as they touch. The
// per-host part writes one physical run (guest_memory_gpu_write_contiguous).
#include "hle/memory/guest_memory_topology.hpp"

#include <algorithm>
#include <vector>

namespace prosper {
namespace {

// The mappings under a range, or nothing where some byte of it is not committed direct memory.
std::vector<GuestMemoryMappingSlice> direct_slices(uint64_t address, uint64_t bytes) {
    std::vector<GuestMemoryMappingSlice> slices;
    auto coverage = GuestMemoryMappingCoverage::Incomplete;
    if (!guest_memory_mapping_slices_now(address, bytes, slices, &coverage) ||
        coverage != GuestMemoryMappingCoverage::Complete ||
        !std::ranges::all_of(slices, [&](const GuestMemoryMappingSlice& slice) {
            return slice.direct &&
                   guest_memory_gpu_write_contiguous_supported(address + slice.offset, slice.bytes);
        }))
        slices.clear();
    return slices;
}

}   // namespace

bool guest_memory_gpu_write_supported(uint64_t destination, size_t bytes) {
    if (!destination || !bytes || destination > UINT64_MAX - bytes) return false;
    return guest_memory_gpu_write_contiguous_supported(destination, bytes) ||
           !direct_slices(destination, bytes).empty();
}

bool guest_memory_gpu_write(uint64_t destination, const void* source, size_t bytes) {
    if (!source || !destination || !bytes || destination > UINT64_MAX - bytes) return false;
    const bool contiguous = guest_memory_gpu_write_contiguous_supported(destination, bytes);
    const uint64_t source_address = reinterpret_cast<uintptr_t>(source);
    // The write of one run from one run moves its bytes in the right order itself.
    if (contiguous && guest_memory_gpu_write_contiguous_supported(source_address, bytes))
        return guest_memory_gpu_write_contiguous(destination, source, bytes);
    const auto* input = static_cast<const uint8_t*>(source);
    // Otherwise a piece may overwrite what a later one still has to read, also through another
    // address.
    std::vector<uint8_t> staged;
    if (guest_memory_topology_relation(destination, bytes, source_address, bytes) ==
        GuestMemoryTopologyRelation::Overlap) {
        staged.assign(input, input + bytes);
        input = staged.data();
    }
    if (contiguous) return guest_memory_gpu_write_contiguous(destination, input, bytes);
    const auto slices = direct_slices(destination, bytes);
    if (slices.empty()) return false;
    return std::ranges::all_of(slices, [&](const GuestMemoryMappingSlice& slice) {
        return guest_memory_gpu_write_contiguous(destination + slice.offset, input + slice.offset,
                                                 slice.bytes);
    });
}

}   // namespace prosper
