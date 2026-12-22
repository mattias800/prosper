#pragma once
// mapping_class.hpp -- which KIND of host memory backs an address, and how far that allocation reaches.
//
// Two users with different stakes: a diagnostic census reads the kind, and the Windows flexible-memory
// search decides WHERE GUEST MEMORY GOES from `address_span_at`.
//
// Windows `GetWriteWatch` tracks private allocations only and rejects every section view with
// ERROR_INVALID_PARAMETER, so a fault-free write watch there is bounded by how much of the guest's
// memory is MEM_PRIVATE versus MEM_MAPPED. This answers that question straight from the OS, with no
// dependence on how the memory HLE tracks its own mappings. Used by the validation census
// (the [validation-census] exit summary).
#include <cstdint>

namespace prosper::host {

enum class MappingClass : int {
    Untracked = 0,    // not committed host memory (free or unmapped)
    Private = 1,      // MEM_PRIVATE: GetWriteWatch can track it
    MappedView = 2,   // MEM_MAPPED: a section view (direct memory); GetWriteWatch rejects it
    Other = 3,        // MEM_IMAGE, or a platform with no such distinction
};

MappingClass classify_host_mapping(uint64_t address);

// A run of address space around an address: either free, or unavailable to a new allocation.
struct AddressSpan {
    uint64_t begin = 0;
    uint64_t end = 0;   // one past the last byte
    bool free = false;
};

// The span holding `address`, for a search that steps through address space. An occupied span is the whole
// allocation or view where the OS can name it, whatever mix of reserved, committed and protected pages it
// holds. False when the address cannot be queried, and on platforms whose search does not need this.
bool address_span_at(uint64_t address, AddressSpan& span);

// The same question answered page state by page state: correct, but slow on a large view. It is what
// `address_span_at` uses for free space and where the OS lacks the quick query; declared so a test can reach it.
bool address_span_by_pages(uint64_t address, AddressSpan& span);

// Whether the classes distinguish anything on this platform. False where every address is `Other`, so a
// report need not print rows that read like a measurement but are a constant.
bool host_mapping_classification_informative();

}  // namespace prosper::host
