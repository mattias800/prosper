#include "gpu/execute/ngg_subgroup_geometry.hpp"

#include "diagnostics/env_cache.hpp"
#include "diagnostics/env_numeric.hpp"
#include "diagnostics/exit_reports.hpp"
#include "gpu/recompiler/ngg_subgroup_shell.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace prosper::gpu {
namespace {

// The launch records of one frame of Kena's cave are about 80 MiB, most of them the same mesh in
// several passes. The renderer keeps a copy of the same size on the GPU.
constexpr uint64_t kDefaultLimitBytes = 256ull << 20;
constexpr uint64_t kMaxLimitBytes = 4096ull << 20;

struct Key {
    NggDrawShape shape;
    NggSubgroupLimits limits;
    NggSubgroupBudget budget;
    uint64_t hash = 0;

    bool operator==(const Key& other) const {
        const NggDrawShape &a = shape, &b = other.shape;
        return hash == other.hash && a.topology == b.topology && a.vertex_count == b.vertex_count &&
               a.instance_count == b.instance_count && a.first_vertex == b.first_vertex &&
               limits == other.limits && budget == other.budget && !a.indices == !b.indices &&
               (a.indices == b.indices || *a.indices == *b.indices);
    }
};
struct KeyHash {
    size_t operator()(const Key& key) const { return static_cast<size_t>(key.hash); }
};

uint64_t mix(uint64_t hash, uint64_t value) {
    hash = (hash ^ value) * 0x9e3779b97f4a7c15ull;
    return hash ^ (hash >> 32u);
}

uint64_t hash_of(const Key& key) {
    const NggDrawShape& shape = key.shape;
    uint64_t hash = mix(uint64_t{shape.vertex_count} << 32u | shape.instance_count,
                        uint64_t{shape.first_vertex} << 8u | static_cast<uint8_t>(shape.topology));
    if (!shape.indices) return hash;
    const std::vector<uint32_t>& indices = *shape.indices;
    size_t i = 0;
    for (; i + 1 < indices.size(); i += 2)
        hash = mix(hash, uint64_t{indices[i]} << 32u | indices[i + 1]);
    return mix(hash, i < indices.size() ? uint64_t{indices[i]} + 1u : 0u);
}

struct Cache {
    struct Entry {
        std::shared_ptr<const NggSubgroupGeometry> geometry;
        std::list<const Key*>::iterator use;
        uint64_t bytes = 0;
    };
    std::mutex mutex;
    std::unordered_map<Key, Entry, KeyHash> entries;
    std::list<const Key*> uses;   // the least recent first
    NggGeometryCacheStats stats;
    uint64_t limit = configured_limit();

    static uint64_t configured_limit() {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): one read when the cache is made
        const char* text = PROSPER_ENV_VALUE("PROSPER_NGG_GEOMETRY_CACHE_MB");
        return diag::env_u64_or_default_capped("PROSPER_NGG_GEOMETRY_CACHE_MB", text,
                                               kDefaultLimitBytes >> 20u, kMaxLimitBytes >> 20u,
                                               "MiB")
               << 20u;
    }
    void trim(uint64_t bound) {
        while (stats.bytes > bound && !uses.empty()) {
            const auto oldest = entries.find(*uses.front());
            uses.pop_front();
            stats.bytes -= oldest->second.bytes;
            entries.erase(oldest);
            ++stats.evictions;
        }
        stats.entries = entries.size();
    }
};

Cache& cache() {
    // Leaked on purpose: the renderer's copies must not go while the process exits.
    static Cache& instance = *new Cache;
    return instance;
}

void report_geometry_cache() {
    const NggGeometryCacheStats stats = ngg_geometry_cache_stats();
    std::fprintf(stderr,
                 "[ngg-geometry] %llu draws reused a mesh, %llu built one; %llu meshes, %.0f MiB, "
                 "%llu evictions\n",
                 static_cast<unsigned long long>(stats.hits),
                 static_cast<unsigned long long>(stats.builds),
                 static_cast<unsigned long long>(stats.entries),
                 static_cast<double>(stats.bytes) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(stats.evictions));
}

}   // namespace

uint64_t NggSubgroupGeometry::bytes() const {
    uint64_t total = 0;
    for (const Group& group : groups) total += group.launch->words.size() * sizeof(uint32_t);
    return total;
}

std::shared_ptr<const NggSubgroupGeometry> build_ngg_geometry(const NggDrawShape& shape,
                                                              const NggSubgroupLimits& limits,
                                                              const NggSubgroupBudget& budget) {
    // The launch record is v0..v8 then s3 (ngg_subgroup_shell.hpp); the shell derives s2.
    static_assert(kNggLaunchWordsPerLane == std::size(NggLaneLaunch{}.v) + 1u &&
                      kNggLaunchS3Word == std::size(NggLaneLaunch{}.v),
                  "a launch record is the lane's VGPRs v0..v8 followed by s3");
    auto geometry = std::make_shared<NggSubgroupGeometry>();
    const NggSubgroupPlan plan = plan_ngg_subgroups(shape, limits, budget);
    if (!plan.ok()) geometry->refusal = "ngg-draw-plan " + plan.refusal;
    if (plan.ok() && plan.subgroups.empty()) geometry->refusal = "ngg-draw-empty";
    if (!geometry->refusal.empty()) return geometry;
    geometry->subgroups = static_cast<uint32_t>(plan.subgroups.size());

    // One group per distinct wave count, ascending.
    std::map<uint32_t, size_t> subgroups_of;
    for (const NggSubgroup& subgroup : plan.subgroups) ++subgroups_of[subgroup.waves];
    std::map<uint32_t, uint32_t> group_of;
    std::vector<std::shared_ptr<NggLaunchWords>> launches;
    for (const auto& [waves, count] : subgroups_of) {
        group_of[waves] = static_cast<uint32_t>(launches.size());
        auto launch = std::make_shared<NggLaunchWords>();
        launch->words.resize(count * waves * limits.wave_lanes * kNggLaunchWordsPerLane);
        geometry->groups.push_back({waves, 0, launch});
        launches.push_back(std::move(launch));
    }
    for (const NggSubgroup& subgroup : plan.subgroups) {
        const uint32_t index = group_of[subgroup.waves];
        NggSubgroupGeometry::Group& group = geometry->groups[index];
        const size_t block_words = size_t{group.waves} * limits.wave_lanes * kNggLaunchWordsPerLane;
        uint32_t* out = launches[index]->words.data() + group.blocks * block_words;
        for (uint32_t wave = 0; wave < group.waves; ++wave) {
            const uint32_t s3 = ngg_merged_wave_info(subgroup, wave, limits.wave_lanes);
            for (uint32_t lane = 0; lane < limits.wave_lanes; ++lane) {
                const NggLaneLaunch launch = ngg_lane_launch(subgroup, limits, wave, lane);
                out = std::copy(std::begin(launch.v), std::end(launch.v), out);
                *out++ = s3;
            }
        }
        if (!geometry->runs.empty() && geometry->runs.back().group == index)
            ++geometry->runs.back().blocks;
        else
            geometry->runs.push_back({index, group.blocks, 1u});
        ++group.blocks;
    }
    return geometry;
}

std::shared_ptr<const NggSubgroupGeometry> cached_ngg_geometry(const NggDrawShape& shape,
                                                               const NggSubgroupLimits& limits,
                                                               const NggSubgroupBudget& budget) {
    static std::once_flag reported;
    std::call_once(reported, [] { diagnostics::register_exit_report(report_geometry_cache); });
    Cache& c = cache();
    Key key{shape, limits, budget, 0};
    key.hash = hash_of(key);
    {
        const std::scoped_lock lock(c.mutex);
        if (const auto found = c.entries.find(key); found != c.entries.end()) {
            c.uses.splice(c.uses.end(), c.uses, found->second.use);
            ++c.stats.hits;
            return found->second.geometry;
        }
    }
    auto geometry = build_ngg_geometry(shape, limits, budget);
    const uint64_t bytes = geometry->bytes() + sizeof(Key) +
                           (shape.indices ? shape.indices->size() * sizeof(uint32_t) : 0u);
    const std::scoped_lock lock(c.mutex);
    ++c.stats.builds;
    if (bytes > c.limit) return geometry;
    const auto [entry, inserted] = c.entries.try_emplace(std::move(key));
    if (!inserted) return entry->second.geometry;   // another thread built the same mesh
    entry->second = {geometry, c.uses.insert(c.uses.end(), &entry->first), bytes};
    c.stats.bytes += bytes;
    c.trim(c.limit);
    return geometry;
}

NggGeometryCacheStats ngg_geometry_cache_stats() {
    Cache& c = cache();
    const std::scoped_lock lock(c.mutex);
    return c.stats;
}

void reset_ngg_geometry_cache_for_test(uint64_t limit_bytes) {
    Cache& c = cache();
    const std::scoped_lock lock(c.mutex);
    c.entries.clear();
    c.uses.clear();
    c.stats = {};
    c.limit = limit_bytes ? limit_bytes : Cache::configured_limit();
}

}   // namespace prosper::gpu
