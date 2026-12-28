#include "hle/memory/prt_holes.hpp"
#include "host/memory/guest_memory_map.hpp"
#include "host/platform/hidden_pages.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <mutex>

namespace prosper {
namespace {

struct Aperture {
    uint64_t base = 0, end = 0;
};
constexpr int kApertures = 3;
std::mutex g_mutex;
std::array<Aperture, kApertures> g_apertures;

bool make_readable(uint64_t base, uint64_t size) {
    constexpr int kRead = 1;
    if (host::kCanReadReservedPages && host::protect_pages(base, size, kRead)) return true;
    static std::atomic<bool> told{false};
    if (!told.exchange(true))
        (void)std::fprintf(
            stderr,
            "[prt] the unbacked pages at 0x%llx+0x%llx stay unreadable: textures with "
            "holes there are refused\n",
            static_cast<unsigned long long>(base), static_cast<unsigned long long>(size));
    return false;
}
}   // namespace

void prt_range_reserved(uint64_t base, uint64_t size) {
    std::array<Aperture, kApertures> apertures;
    {
        const std::scoped_lock lock(g_mutex);
        apertures = g_apertures;
    }
    for (const Aperture& aperture : apertures) {
        const uint64_t first = std::max(base, aperture.base);
        const uint64_t end = std::min(base + size, aperture.end);
        if (first < end && make_readable(first, end - first))
            host::notify_guest_mapping_added(first, end - first, true);
    }
}

void prt_aperture_set(int index, uint64_t base, uint64_t size) {
    if (index < 0 || index >= kApertures || base > UINT64_MAX - size) return;
    {
        const std::scoped_lock lock(g_mutex);
        g_apertures.at(static_cast<size_t>(index)) = {.base = base, .end = base + size};
    }
    for (const auto& [first, bytes] : protect_reserved_parts_in(base, size, make_readable))
        host::notify_guest_mapping_added(first, bytes, true);
}

}   // namespace prosper
