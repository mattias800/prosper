// retained_destinations.cpp -- see retained_destinations.hpp.
#include "gpu/pm4/retained_destinations.hpp"

#include "host/memory/guest_memory_topology.hpp"

#include <algorithm>

namespace prosper::gpu {
namespace {
// Writes this close together share an area. A wider gap makes fewer areas, but more of them would
// reach over memory that somebody reads.
constexpr uint64_t kGap = 4096;

bool apart(uint64_t address, uint64_t bytes, uint64_t begin, uint64_t length) {
    return guest_memory_topology_relation(address, bytes, begin, length) ==
           GuestMemoryTopologyRelation::Disjoint;
}
}   // namespace

void RetainedDestinations::add(const Range& write) {
    if (write.begin > UINT64_MAX - write.bytes) {   // no area can hold it; its own check refuses it
        areas_.push_back({write.begin, UINT64_MAX, {write}});
        return;
    }
    const uint64_t end = write.begin + write.bytes;
    // The latest areas first: a run of writes goes on where it was.
    const auto near = std::find_if(areas_.rbegin(), areas_.rend(), [&](const Area& area) {
        return area.end != UINT64_MAX && write.begin <= area.end + kGap && area.begin <= end + kGap;
    });
    if (near == areas_.rend()) {
        areas_.push_back({write.begin, end, {write}});
        return;
    }
    near->begin = std::min(near->begin, write.begin);
    near->end = std::max(near->end, end);
    if (!(near->writes.back() == write)) near->writes.push_back(write);
}

bool RetainedDestinations::may_overlap(uint64_t address, uint64_t bytes) const {
    return std::any_of(areas_.begin(), areas_.end(), [&](const Area& area) {
        if (area.writes.size() > 1 && apart(address, bytes, area.begin, area.end - area.begin))
            return false;
        return std::any_of(area.writes.begin(), area.writes.end(), [&](const Range& write) {
            return !apart(address, bytes, write.begin, write.bytes);
        });
    });
}

}   // namespace prosper::gpu
