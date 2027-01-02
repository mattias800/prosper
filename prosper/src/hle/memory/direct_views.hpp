#pragma once

#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/guest_write_watch.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <vector>

namespace prosper {

// One guest view of direct memory. `prot` is in mmap's PROT_ bits.
struct DirectView {
    uint64_t base, size, phys;
    int prot;
};

// The committed direct views among `mappings` that lie in [base, base+len), clipped to it.
// `direct` is the query flag that marks direct memory.
template <class Mappings>
std::vector<DirectView> direct_views_in(const Mappings& mappings, uint64_t base, uint64_t len,
                                        uint32_t direct) {
    std::vector<DirectView> views;
    for (const auto& mapping : mappings) {
        const uint64_t lo = std::max(base, mapping.base);
        const uint64_t hi = std::min(base + len, mapping.base + mapping.size);
        if (lo < hi && mapping.committed && (mapping.query_flags & direct))
            views.push_back({lo, hi - lo, mapping.offset + (lo - mapping.base), mapping.prot});
    }
    return views;
}

// The other way round: every view, or part of one, that shows [phys, phys + len).
template <class Mappings>
std::vector<DirectView> views_of_physical(const Mappings& mappings, uint64_t phys, uint64_t len,
                                          uint32_t direct) {
    std::vector<DirectView> views;
    for (const auto& mapping : mappings) {
        if (!mapping.committed || !(mapping.query_flags & direct)) continue;
        const uint64_t lo = std::max(phys, mapping.offset);
        const uint64_t hi = std::min(phys + len, mapping.offset + mapping.size);
        if (lo < hi)
            views.push_back({mapping.base + (lo - mapping.offset), hi - lo, lo, mapping.prot});
    }
    return views;
}

// The owners of page protection are told that a view goes BEFORE it goes. When the host then refuses,
// the view still shows its memory: a result that is not hidden from it would leave old bytes there,
// and a store through it would be missed. So it is entered again. errno stays the host's answer.
inline void restore_kept_result_views(const std::vector<DirectView>& views) {
    const int error = errno;
    for (const DirectView& view : views)
        host::deferred_guest_results_map(view.base, view.size, view.phys, view.prot);
    errno = error;
}
inline void restore_direct_views(const std::vector<DirectView>& views) {
    const int error = errno;
    restore_kept_result_views(views);
    for (const DirectView& view : views)
        host::guest_write_watch_notify_direct_mapping_added(view.base, view.size, view.phys,
                                                            static_cast<uint32_t>(view.prot));
    errno = error;
}

// Removes guest memory that may show `views` of direct memory; `host_unmap()` says whether the host
// did it. False: refused, and all is as it was.
template <class HostUnmap>
bool unmap_guest_range(const std::vector<DirectView>& views, uint64_t base, uint64_t len,
                       HostUnmap&& host_unmap) {
    host::guest_write_watch_notify_direct_mapping_removed(base, len);   // #1144 B3/B4
    if (host_unmap()) return true;
    restore_direct_views(views);
    return false;
}

}   // namespace prosper
