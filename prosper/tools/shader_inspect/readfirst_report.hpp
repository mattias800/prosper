// readfirst_report.hpp -- `shader_inspect --readfirst`: how each V_READFIRSTLANE_B32 of the
// recompiled module got its value (src/gpu/recompiler/rdna2_readfirst_route.hpp). Printed when main
// returns, whichever mode produced the recompile.
#pragma once

#include "gpu/recompiler/rdna2_readfirst_route.hpp"

#include <array>
#include <cstddef>
#include <cstdio>

namespace prosper::tools {

struct ReadfirstReport {
    gpu::ReadfirstCapture capture;
    ReadfirstReport() = default;
    ReadfirstReport(const ReadfirstReport&) = delete;
    ReadfirstReport& operator=(const ReadfirstReport&) = delete;
    ~ReadfirstReport() {
        std::array<size_t, gpu::kReadfirstRoutes> counts{};
        for (const auto& site : capture.sites()) {
            ++counts[static_cast<size_t>(site.route)];
            std::printf("readfirst pc=%u s%d=v%d route=%s\n", site.pc, site.dst, site.src,
                        gpu::readfirst_route_name(site.route));
        }
        std::printf("readfirst-end sites=%zu", capture.sites().size());
        for (size_t route = 0; route < counts.size(); ++route)
            std::printf(" %s=%zu",
                        gpu::readfirst_route_name(static_cast<gpu::ReadfirstRoute>(route)),
                        counts[route]);
        std::printf("\n");
    }
};

}   // namespace prosper::tools
