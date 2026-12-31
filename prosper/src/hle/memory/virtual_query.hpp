// virtual_query.hpp — what sceKernelVirtualQuery answers, for every host.
//
// Contract: an address inside a mapping gives that mapping. Outside every mapping the answer is
// EACCES, unless the caller sets bit 0 of the flags ("find next"): then it is the next mapping, or
// EACCES when none follows. sceKernelDirectMemoryQuery has the same rule (#1129).
//
// CONFIDENCE: HIGH for "find next" and for EACCES as the end. Star Wars: Galactic Racer walks an
// address range that way (eboot+0x8189f). It maps the gap before the start it gets, continues at the
// end, and ends the process on any error but 0x8002000d.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace prosper {

struct VirtualRegion {
    static constexpr uint32_t kFlexible = 0x01, kDirect = 0x02, kCommitted = 0x10;
    uint64_t start = 0, end = 0, offset = 0;
    uint32_t prot = 0;   // SCE protection bits; zero for a reservation
    int32_t memory_type = 0;
    uint32_t flags = 0;
    char name[32] = {};
};

template <class Mapping>
VirtualRegion virtual_region_of(const Mapping& mapping) {
    VirtualRegion region;
    region.start = mapping.base;
    region.end = mapping.base + mapping.size;
    region.prot = mapping.committed ? mapping.guest_prot : 0u;
    if (mapping.query_flags & VirtualRegion::kDirect) {
        region.offset = mapping.offset;
        region.memory_type = mapping.memory_type;
    }
    region.flags = mapping.query_flags | (mapping.committed ? VirtualRegion::kCommitted : 0u);
    std::memcpy(region.name, mapping.name, sizeof(region.name));
    return region;
}

// `tracked(address, mapping)` finds the mapping that prosper recorded at an address, `next(address)`
// the start of the first one above it (0: none), and `host(address, start, end, prot)` what the host
// has there: module images and thread stacks are mapped without a record.
template <class Mapping, class Tracked, class Next, class Host>
bool find_virtual_region(uint64_t address, bool find_next, Tracked&& tracked, Next&& next, Host&& host,
                         VirtualRegion& region) {
    Mapping mapping{};
    if (tracked(address, mapping)) {
        region = virtual_region_of(mapping);
        return true;
    }
    region = {};
    if (host(address, region.start, region.end, region.prot) && region.prot) {
        region.flags = VirtualRegion::kFlexible | VirtualRegion::kCommitted;
        return true;
    }
    if (!find_next) return false;
    const uint64_t start = next(address);
    if (!start || !tracked(start, mapping)) return false;
    region = virtual_region_of(mapping);
    return true;
}

// SceKernelVirtualQueryInfo, in as many bytes as the caller has room for.
inline void write_virtual_query_info(uint8_t* info, uint64_t size, const VirtualRegion& region) {
    uint8_t full[0x41] = {};
    std::memcpy(full + 0x00, &region.start, 8);
    std::memcpy(full + 0x08, &region.end, 8);
    std::memcpy(full + 0x10, &region.offset, 8);
    std::memcpy(full + 0x18, &region.prot, 4);
    std::memcpy(full + 0x1c, &region.memory_type, 4);
    full[0x20] = static_cast<uint8_t>(region.flags);
    std::memcpy(full + 0x21, region.name, sizeof(region.name));
    std::memcpy(info, full, std::min<uint64_t>(size ? size : sizeof(full), sizeof(full)));
}

}   // namespace prosper
