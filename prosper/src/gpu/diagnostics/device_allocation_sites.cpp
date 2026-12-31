#include "gpu/diagnostics/device_allocation_sites.hpp"

#include "diagnostics/exit_census.hpp"
#include "gpu/memory/device_memory_recycler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <map>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {

bool print_device_allocation_sites();

struct Sites {
    std::mutex mutex;
    // A lock and a map are cheap next to the driver call that has just been made.
    std::map<std::pair<std::string_view, uint32_t>, DeviceAllocationSite> by_place;
    struct Held {
        DeviceAllocationSite* site;
        uint64_t bytes;
    };
    std::unordered_map<uint64_t, Held> held;   // by memory

    DeviceAllocationSite& at(const std::source_location& where) {
        DeviceAllocationSite& site = by_place[{where.file_name(), where.line()}];
        site.file = where.file_name();
        site.line = where.line();
        return site;
    }
    void give_back(uint64_t memory) {
        const auto found = held.find(memory);
        if (found == held.end()) return;   // imported: it was never counted here
        --found->second.site->held;
        found->second.site->held_bytes -= found->second.bytes;
        held.erase(found);
    }
    // Whoever had it before, a pool passed it on.
    void hold(DeviceAllocationSite& site, uint64_t memory, uint64_t bytes) {
        give_back(memory);
        held[memory] = {&site, bytes};
        ++site.held;
        site.held_bytes += bytes;
        site.most_held_bytes = std::max(site.most_held_bytes, site.held_bytes);
    }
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

void note_device_alloc_site(const std::source_location& where, uint64_t memory, uint64_t bytes,
                            std::chrono::nanoseconds took) {
    const auto ns = static_cast<uint64_t>(took.count());
    Sites& all = sites();
    const std::scoped_lock lock(all.mutex);
    DeviceAllocationSite& site = all.at(where);
    ++site.allocations;
    site.bytes += bytes;
    site.nanoseconds += ns;
    site.longest_ns = std::max(site.longest_ns, ns);
    all.hold(site, memory, bytes);
}

void note_device_memory_taken(const std::source_location& where, uint64_t memory, uint64_t bytes) {
    Sites& all = sites();
    const std::scoped_lock lock(all.mutex);
    all.hold(all.at(where), memory, bytes);
}

void note_device_memory_returned(uint64_t memory) {
    Sites& all = sites();
    const std::scoped_lock lock(all.mutex);
    all.give_back(memory);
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
const char* file_name(const DeviceAllocationSite& site) {
    const std::string_view path{site.file};
    const size_t slash = path.find_last_of("/\\");
    return site.file + (slash == std::string_view::npos ? 0 : slash + 1);
}
}   // namespace

void report_device_memory_holders(const char* why) {
    std::vector<DeviceAllocationSite> most = device_allocation_sites();
    std::ranges::sort(most, std::ranges::greater{}, &DeviceAllocationSite::held_bytes);
    constexpr size_t kMost = 6;
    constexpr uint64_t kWorthALine = 64ull << 20u;
    for (size_t i = 0; i < std::min(most.size(), kMost); ++i) {
        const DeviceAllocationSite& site = most[i];
        if (site.held_bytes < kWorthALine) break;
        std::fprintf(stderr,
                     "[gpu-mem] %s: held by %s:%u: %llu MiB in %llu pieces (at most %llu MiB)\n",
                     why, file_name(site), site.line,
                     static_cast<unsigned long long>(site.held_bytes >> 20u),
                     static_cast<unsigned long long>(site.held),
                     static_cast<unsigned long long>(site.most_held_bytes >> 20u));
    }
}

namespace {
bool print_device_allocation_sites() {
    std::vector<DeviceAllocationSite> worst = device_allocation_sites();
    if (worst.empty()) return false;
    constexpr size_t kMost = 10;
    if (worst.size() > kMost) worst.resize(kMost);
    for (const DeviceAllocationSite& site : worst) {
        std::fprintf(
            stderr,
            "[device-memory] %llu new allocations, %llu MiB, %.1f s (longest %.0f ms): %s:%u\n",
            static_cast<unsigned long long>(site.allocations),
            static_cast<unsigned long long>(site.bytes >> 20u),
            static_cast<double>(site.nanoseconds) / 1e9, static_cast<double>(site.longest_ns) / 1e6,
            file_name(site), site.line);
    }
    report_device_memory_holders("at exit");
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
