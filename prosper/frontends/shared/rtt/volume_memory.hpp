// The physical memory that stood behind a renderer-owned volume when the renderer wrote it.
//
// Games map one block of memory at several addresses, so a volume and a texture that share no address
// may still share bytes. The guest's mapping table answers that while both are mapped. A game also
// takes the mapping of a short-lived volume away, and the table then says nothing: every texture and
// every write counted as one that may touch the volume. The Lord of the Rings: Gollum lost 400 draws
// in each frame that way. What was mapped at the time of the write still tells.
#pragma once

#include "hle/memory/renderer_tracked_mapping.hpp"
#include "host/memory/guest_memory_topology.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace prosper::frontend {

struct VolumeMemory {
    // Offsets are from the volume's address. Empty when nothing there was mapped by the guest.
    std::vector<GuestMemoryMappingSlice> slices;
    uint64_t mapping_generation = 0;   // when the slices were looked up, or just before

    static VolumeMemory of(uint64_t address, uint64_t bytes) {
        VolumeMemory memory;
        memory.mapping_generation = prosper_renderer_tracked_mapping_generation();
        if (guest_memory_mapping_slices_now(address, bytes, memory.slices, nullptr)) return memory;
        // A footprint is an upper bound and may run past what the guest mapped.
        constexpr uint64_t kGranule = 0x4000;   // the guest's page
        std::vector<GuestMemoryMappingSlice> part;
        for (uint64_t at = 0; at < bytes; at += kGranule) {
            const uint64_t count = std::min(kGranule, bytes - at);
            if (!guest_memory_mapping_slices_now(address + at, count, part, nullptr)) continue;
            for (GuestMemoryMappingSlice& slice : part) {
                slice.offset += at;
                memory.slices.push_back(slice);
            }
        }
        return memory;
    }

    // The parts of this volume, as {offset, bytes}, whose bytes `other` has as well. Nullopt when
    // either one's memory is not known. Memory that is not direct has one address only.
    std::optional<std::vector<std::pair<uint64_t, uint64_t>>>
    shared_with(const VolumeMemory& other) const {
        if (slices.empty() || other.slices.empty()) return std::nullopt;
        std::vector<std::pair<uint64_t, uint64_t>> shared;
        for (const GuestMemoryMappingSlice& mine : slices)
            for (const GuestMemoryMappingSlice& theirs : other.slices) {
                if (!mine.direct || !theirs.direct) continue;
                const uint64_t begin = std::max(mine.physical, theirs.physical);
                const uint64_t end =
                    std::min(mine.physical + mine.bytes, theirs.physical + theirs.bytes);
                if (begin < end)
                    shared.emplace_back(mine.offset + begin - mine.physical, end - begin);
            }
        return shared;
    }
};

}   // namespace prosper::frontend
