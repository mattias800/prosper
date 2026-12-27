#pragma once

#include "hle/memory/renderer_tracked_mapping_cache.hpp"
#include "host/memory/guest_memory_topology.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <vector>

// The renderer asks tens of thousands of times per frame whether two address ranges share physical
// memory, mostly about the same few hundred ranges. Each thread keeps what a range resolved to for
// as long as the mapping table's set of mappings stays the same.
namespace prosper::detail {

struct ResolvedGuestRange {
    enum class Kind : uint8_t {
        None,       // an empty cache entry
        Uncovered,  // part of the range is not committed memory the table knows
        Private,    // no part is direct memory
        Direct,     // one run of physical memory that starts at `physical`
        Mixed,      // several runs, or direct and private parts: only the table can answer
    };
    uint64_t address = 0, bytes = 0, physical = 0;
    Kind kind = Kind::None;
};

// The caller holds the table's lock. `bytes` is not zero and the range does not wrap.
template <typename Mapping>
ResolvedGuestRange resolve_guest_range(const std::vector<Mapping>& maps, uint32_t direct_flag,
                                       uint64_t address, uint64_t bytes) {
    using Kind = ResolvedGuestRange::Kind;
    ResolvedGuestRange range{address, bytes, 0, Kind::Uncovered};
    const uint64_t end = address + bytes;
    auto mapping = std::upper_bound(
        maps.begin(), maps.end(), address,
        [](uint64_t value, const Mapping& candidate) { return value < candidate.base; });
    if (mapping == maps.begin()) return range;
    --mapping;
    Kind kind = Kind::None;
    uint64_t physical = 0;
    for (uint64_t cursor = address; cursor < end; ++mapping) {
        if (mapping == maps.end() || !mapping->committed || mapping->base > cursor ||
            mapping->size > UINT64_MAX - mapping->base || cursor - mapping->base >= mapping->size)
            return range;
        const uint64_t into = cursor - mapping->base;
        if (!(mapping->query_flags & direct_flag)) {
            kind = kind == Kind::None || kind == Kind::Private ? Kind::Private : Kind::Mixed;
        } else if (mapping->offset > UINT64_MAX - into ||
                   mapping->offset + into > UINT64_MAX - bytes) {
            kind = Kind::Mixed;
        } else if (kind == Kind::None) {
            kind = Kind::Direct;
            physical = mapping->offset + into;
        } else if (kind != Kind::Direct ||
                   mapping->offset + into != physical + (cursor - address)) {
            kind = Kind::Mixed;
        }
        cursor = std::min(end, mapping->base + mapping->size);
    }
    range.kind = kind;
    range.physical = physical;
    return range;
}

class ResolvedRangeCache {
public:
    template <typename Mapping>
    ResolvedGuestRange find(const std::vector<Mapping>& maps, std::mutex& table,
                            uint32_t direct_flag, uint64_t address, uint64_t bytes) {
        sync(renderer_tracked_mapping_generation().load());
        ResolvedGuestRange& entry = entries_[slot(address, bytes)];
        if (entry.kind != ResolvedGuestRange::Kind::None && entry.address == address &&
            entry.bytes == bytes)
            return entry;
        const std::scoped_lock lock(table);
        sync(renderer_tracked_mapping_generation().load());
        entry = resolve_guest_range(maps, direct_flag, address, bytes);
        return entry;
    }

private:
    static size_t slot(uint64_t address, uint64_t bytes) {
        return static_cast<size_t>(((address >> 8u) ^ bytes) * 0x9e3779b97f4a7c15ull >> 54u);
    }
    void sync(uint64_t generation) {
        if (generation == generation_) return;
        entries_.fill({});
        generation_ = generation;
    }
    uint64_t generation_ = 0;
    std::array<ResolvedGuestRange, 1024> entries_{};
};

// The answer of mapped_topology_relation (guest_mapping_queries.hpp) for two ranges that are not
// empty, do not wrap and share no address. False when only the table can give it.
template <typename Mapping>
bool cached_topology_relation(const std::vector<Mapping>& maps, std::mutex& table,
                              uint32_t direct_flag, uint64_t first_address, uint64_t first_bytes,
                              uint64_t second_address, uint64_t second_bytes,
                              GuestMemoryTopologyRelation& relation) {
    using Kind = ResolvedGuestRange::Kind;
    static thread_local ResolvedRangeCache cache;
    // Both answers have to be from one state of the table.
    const uint64_t generation = renderer_tracked_mapping_generation().load();
    const ResolvedGuestRange first =
        cache.find(maps, table, direct_flag, first_address, first_bytes);
    const ResolvedGuestRange second =
        cache.find(maps, table, direct_flag, second_address, second_bytes);
    if (first.kind == Kind::Mixed || second.kind == Kind::Mixed ||
        renderer_tracked_mapping_generation().load() != generation)
        return false;
    if (first.kind == Kind::Uncovered || second.kind == Kind::Uncovered)
        relation = GuestMemoryTopologyRelation::Unknown;
    else if (first.kind == Kind::Direct && second.kind == Kind::Direct &&
             first.physical < second.physical + second.bytes &&
             second.physical < first.physical + first.bytes)
        relation = GuestMemoryTopologyRelation::Overlap;
    else
        relation = GuestMemoryTopologyRelation::Disjoint;
    return true;
}

}   // namespace prosper::detail
