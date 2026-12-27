// The part of a merged-NGG draw that its vertices alone decide: how they fall into subgroups, and
// what each lane of the shell starts with. No program, address or register value is in it, so every
// pass that draws a mesh, in this frame and the next ones, uses the same one.
#pragma once

#include "gpu/execute/ngg_subgroup_plan.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace prosper::gpu {

struct NggLaunchWords {
    // kNggLaunchWordsPerLane words per invocation, blocks * waves * lanes invocations, plan order.
    std::vector<uint32_t> words;
    // The renderer's copy on the GPU, made at the first use. It goes when these words go and the
    // last submission that reads it is done. Only the thread that records draws touches it.
    mutable std::shared_ptr<const void> device;
};

// A maximal stretch of consecutive plan subgroups with one wave count.
struct NggSubgroupRun {
    uint32_t group = 0;   // index into NggSubgroupGeometry::groups
    uint32_t first_block = 0;   // the run's first block within that group's export region
    uint32_t blocks = 0;
};

struct NggSubgroupGeometry {
    struct Group {
        uint32_t waves = 0;
        uint32_t blocks = 0;   // subgroups with this many waves
        std::shared_ptr<const NggLaunchWords> launch;
    };
    std::vector<Group> groups;   // ascending wave count
    std::vector<NggSubgroupRun> runs;   // plan order
    uint32_t subgroups = 0;
    std::string refusal;   // empty when the geometry is complete
    uint64_t bytes() const;   // of the launch records
};

std::shared_ptr<const NggSubgroupGeometry> build_ngg_geometry(const NggDrawShape& shape,
                                                              const NggSubgroupLimits& limits,
                                                              const NggSubgroupBudget& budget = {});

// The same from a cache that compares index lists by value.
std::shared_ptr<const NggSubgroupGeometry>
cached_ngg_geometry(const NggDrawShape& shape, const NggSubgroupLimits& limits,
                    const NggSubgroupBudget& budget = {});

struct NggGeometryCacheStats {
    uint64_t hits = 0, builds = 0, evictions = 0;
    uint64_t entries = 0, bytes = 0;
};
NggGeometryCacheStats ngg_geometry_cache_stats();
// Empties the cache. `limit_bytes` replaces the bound on what it holds; zero restores the default.
void reset_ngg_geometry_cache_for_test(uint64_t limit_bytes = 0);

}   // namespace prosper::gpu
