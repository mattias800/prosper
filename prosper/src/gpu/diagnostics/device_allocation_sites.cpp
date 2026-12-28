#include "gpu/diagnostics/device_allocation_sites.hpp"

#include "diagnostics/exit_census.hpp"
#include "gpu/memory/device_memory_recycler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <map>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {

bool print_device_allocation_sites();

struct Sites {
    std::mutex mutex;
    // A lock and a map are cheap next to the driver call that has just been made.
    std::map<std::pair<std::string_view, uint32_t>, DeviceAllocationSite> by_place;
};
Sites& sites() {
    static Sites* const made = [] {
        auto* all = new Sites;   // read by an exit report, so never destroyed
        diagnostics::register_census(nullptr, print_device_allocation_sites);
        return all;
    }();
    return *made;
}

}   // namespace

void note_device_alloc_site(const std::source_location& where, uint64_t bytes,
                            std::chrono::nanoseconds took) {
    const auto ns = static_cast<uint64_t>(took.count());
    Sites& all = sites();
    const std::scoped_lock lock(all.mutex);
    DeviceAllocationSite& site = all.by_place[{where.file_name(), where.line()}];
    site.file = where.file_name();
    site.line = where.line();
    ++site.allocations;
    site.bytes += bytes;
    site.nanoseconds += ns;
    site.longest_ns = std::max(site.longest_ns, ns);
}

std::vector<DeviceAllocationSite> device_allocation_sites() {
    std::vector<DeviceAllocationSite> worst;
    Sites& all = sites();
    const std::scoped_lock lock(all.mutex);
    worst.reserve(all.by_place.size());
    for (const auto& [place, site] : all.by_place) worst.push_back(site);
    std::ranges::sort(worst, std::ranges::greater{}, &DeviceAllocationSite::nanoseconds);
    return worst;
}

namespace {
bool print_device_allocation_sites() {
    std::vector<DeviceAllocationSite> worst = device_allocation_sites();
    if (worst.empty()) return false;
    constexpr size_t kMost = 10;
    if (worst.size() > kMost) worst.resize(kMost);
    for (const DeviceAllocationSite& site : worst) {
        const std::string_view path{site.file};
        const size_t slash = path.find_last_of("/\\");
        const char* const name = site.file + (slash == std::string_view::npos ? 0 : slash + 1);
        std::fprintf(
            stderr,
            "[device-memory] %llu new allocations, %llu MiB, %.1f s (longest %.0f ms): %s:%u\n",
            static_cast<unsigned long long>(site.allocations),
            static_cast<unsigned long long>(site.bytes >> 20u),
            static_cast<double>(site.nanoseconds) / 1e9, static_cast<double>(site.longest_ns) / 1e6,
            name, site.line);
    }
    if (const auto kept = device_memory_recycler().stats(); kept.reused)
        std::fprintf(
            stderr,
            "[device-memory] %llu more were served from memory freed before, %llu MiB; at most "
            "%llu MiB of it was idle\n",
            static_cast<unsigned long long>(kept.reused),
            static_cast<unsigned long long>(kept.reused_bytes >> 20u),
            static_cast<unsigned long long>(kept.most_idle_bytes >> 20u));
    return true;
}
}   // namespace

}   // namespace prosper::gpu
