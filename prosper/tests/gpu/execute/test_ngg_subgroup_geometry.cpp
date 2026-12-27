// The vertex half of a merged-NGG draw and its cache (ngg_subgroup_geometry.hpp).

#include "gpu/execute/ngg_subgroup_geometry.hpp"
#include "gpu/recompiler/ngg_subgroup_shell.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

namespace {

using namespace prosper::gpu;

NggSubgroupLimits limits() {
    NggSubgroupLimits out;
    out.es_verts_per_subgroup = out.vert_group_size = 90;
    out.gs_prims_per_subgroup = out.prim_group_size = 64;
    out.max_out_verts_per_subgroup = 192;
    out.gs_max_vert_out = 3;
    out.esgs_item_size = 4;
    return out;
}

// `triangles` triangles that share no vertex, over the vertices from `base` on.
NggDrawShape mesh(uint32_t triangles, uint32_t base = 0, uint32_t instances = 1) {
    auto indices = std::make_shared<std::vector<uint32_t>>();
    indices->reserve(size_t{triangles} * 3u);
    for (uint32_t i = 0; i < triangles * 3u; ++i) indices->push_back(base + i);
    NggDrawShape shape;
    shape.vertex_count = triangles * 3u;
    shape.instance_count = instances;
    shape.indices = std::move(indices);
    return shape;
}

class NggGeometryCache : public ::testing::Test {
protected:
    void SetUp() override { reset_ngg_geometry_cache_for_test(); }
    void TearDown() override { reset_ngg_geometry_cache_for_test(); }
};

TEST(NggGeometry, HoldsTheRecordOfEveryLaneInPlanOrder) {
    // 50 triangles make a full subgroup of two waves and a rest of one, for each instance.
    const NggDrawShape shape = mesh(50, 7, 2);
    const NggSubgroupPlan plan = plan_ngg_subgroups(shape, limits());
    ASSERT_TRUE(plan.ok()) << plan.refusal;
    const auto geometry = build_ngg_geometry(shape, limits());
    ASSERT_TRUE(geometry->refusal.empty()) << geometry->refusal;
    ASSERT_EQ(geometry->subgroups, plan.subgroups.size());
    ASSERT_GT(geometry->runs.size(), 1u) << "the plan must mix wave counts";

    size_t next = 0;
    for (const NggSubgroupRun& run : geometry->runs) {
        const NggSubgroupGeometry::Group& group = geometry->groups.at(run.group);
        for (uint32_t block = 0; block < run.blocks; ++block) {
            const NggSubgroup& subgroup = plan.subgroups.at(next++);
            ASSERT_EQ(group.waves, subgroup.waves);
            const uint32_t* at =
                group.launch->words.data() + size_t{run.first_block + block} * group.waves *
                                                 limits().wave_lanes * kNggLaunchWordsPerLane;
            for (uint32_t wave = 0; wave < group.waves; ++wave)
                for (uint32_t lane = 0; lane < limits().wave_lanes; ++lane) {
                    const NggLaneLaunch launch = ngg_lane_launch(subgroup, limits(), wave, lane);
                    for (const uint32_t vgpr : launch.v) ASSERT_EQ(*at++, vgpr);
                    ASSERT_EQ(*at++, ngg_merged_wave_info(subgroup, wave, limits().wave_lanes));
                }
        }
    }
    EXPECT_EQ(next, plan.subgroups.size());
}

TEST(NggGeometry, NamesWhatItCannotPlan) {
    EXPECT_EQ(build_ngg_geometry(mesh(1, 0, 0), limits())->refusal, "ngg-draw-empty");
    NggSubgroupBudget none;
    none.max_subgroups = 1;
    const auto refused = build_ngg_geometry(mesh(50, 0, 4), limits(), none);
    EXPECT_EQ(refused->refusal.rfind("ngg-draw-plan ", 0), 0u) << refused->refusal;
}

TEST_F(NggGeometryCache, ComparesMeshesByValue) {
    const auto first = cached_ngg_geometry(mesh(3), limits());
    EXPECT_EQ(cached_ngg_geometry(mesh(3), limits()), first) << "another list, the same indices";
    EXPECT_NE(cached_ngg_geometry(mesh(3, 1), limits()), first);
    EXPECT_NE(cached_ngg_geometry(mesh(3, 0, 2), limits()), first);
    NggDrawShape shifted = mesh(3);
    shifted.first_vertex = 5;
    EXPECT_NE(cached_ngg_geometry(shifted, limits()), first);
    NggDrawShape plain = mesh(3);
    plain.indices = nullptr;
    EXPECT_NE(cached_ngg_geometry(plain, limits()), first);
    NggSubgroupLimits other = limits();
    other.esgs_item_size = 8;
    EXPECT_NE(cached_ngg_geometry(mesh(3), other), first);
    const auto stats = ngg_geometry_cache_stats();
    EXPECT_EQ(stats.hits, 1u);
    EXPECT_EQ(stats.builds, 6u);
}

TEST_F(NggGeometryCache, LetsTheLeastRecentlyDrawnMeshGo) {
    const auto held = cached_ngg_geometry(mesh(3), limits());
    const uint64_t one = ngg_geometry_cache_stats().bytes;
    reset_ngg_geometry_cache_for_test(one * 2u);
    const auto a = cached_ngg_geometry(mesh(3, 100), limits());
    const auto b = cached_ngg_geometry(mesh(3, 200), limits());
    EXPECT_EQ(cached_ngg_geometry(mesh(3, 100), limits()), a);
    const auto c = cached_ngg_geometry(mesh(3, 300), limits());
    auto stats = ngg_geometry_cache_stats();
    EXPECT_EQ(stats.evictions, 1u);
    EXPECT_EQ(stats.entries, 2u);
    EXPECT_EQ(stats.bytes, one * 2u);
    EXPECT_EQ(cached_ngg_geometry(mesh(3, 100), limits()), a);
    EXPECT_EQ(cached_ngg_geometry(mesh(3, 300), limits()), c);
    EXPECT_NE(cached_ngg_geometry(mesh(3, 200), limits()), b);
}

TEST_F(NggGeometryCache, AMeshLargerThanTheBoundIsNotKept) {
    reset_ngg_geometry_cache_for_test(64);
    EXPECT_TRUE(cached_ngg_geometry(mesh(3), limits())->refusal.empty());
    EXPECT_EQ(ngg_geometry_cache_stats().entries, 0u);
    EXPECT_EQ(ngg_geometry_cache_stats().bytes, 0u);
}

}   // namespace
