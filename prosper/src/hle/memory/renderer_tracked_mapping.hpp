#pragma once

#include <cstdint>

// The renderer needs only tracked/untracked membership, while the signal-facing numeric query
// also classifies sparse and AMM states. Keep the cache result explicit so diagnostics and tests
// distinguish a warm lookup from the authoritative lookup that populated it.
enum class ProsperRendererTrackedMappingResult : int {
    Untracked = 0,
    AuthoritativeTracked = 1,
    CachedTracked = 2,
};

extern "C" ProsperRendererTrackedMappingResult
prosper_renderer_guest_address_tracked(uint64_t addr);

// Longest leading range backed by guest mappings that are committed and CPU-readable.
// This is mapping metadata, not a host-page probe; a Windows sparse direct page may still
// need materialization before a host reader dereferences it. Reservations return no bytes.
extern "C" uint64_t prosper_renderer_guest_mapped_readable_prefix(
    uint64_t addr, uint64_t bytes);

// The first byte of [addr, end) that is committed, readable or not, or `end`. Reservations are
// skipped.
extern "C" uint64_t prosper_renderer_next_committed_guest_byte(uint64_t addr, uint64_t end);

// The guest has mapped nothing in the range, whether it reserved it or not. False for a range the
// guest could not map anything at.
extern "C" bool prosper_renderer_guest_range_is_unmapped(uint64_t addr, uint64_t bytes);

// Advances whenever the set of tracked guest mappings changes. A result derived from the mapping table
// (such as a window clamp) stays valid exactly while this value is unchanged.
extern "C" uint64_t prosper_renderer_tracked_mapping_generation();
