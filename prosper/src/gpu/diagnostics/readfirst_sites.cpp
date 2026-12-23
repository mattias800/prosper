// Adapts the compiler's port for own-lane V_READFIRSTLANE_B32 results to the always-on observer.
#include "diagnostics/perf/readfirst_own_lane.hpp"
#include "gpu/recompiler/rdna2_readfirst_route.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace prosper::gpu {
void observe_readfirst_sites(const char* stage, uint64_t program, uint32_t wave_size,
                             std::span<const ReadfirstSite> sites) {
    constexpr size_t kNamedSites = 6;
    diagnostics::perf::OwnLaneReadProgram row;
    row.stage = stage;
    row.wave_size = wave_size;
    for (const auto& site : sites) {
        if (site.route != ReadfirstRoute::OwnLane) continue;
        if (row.reads++ >= kNamedSites) continue;
        if (!row.sites.empty()) row.sites += ',';
        row.sites += 's' + std::to_string(site.dst) + "=v" + std::to_string(site.src) + '@' +
                     std::to_string(site.pc);
    }
    if (row.reads) diagnostics::perf::note_own_lane_readfirst(program, row);
}
}   // namespace prosper::gpu
