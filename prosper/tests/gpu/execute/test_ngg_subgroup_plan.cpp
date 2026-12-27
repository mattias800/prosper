// The merged-NGG subgroup planner (ngg_subgroup_plan.hpp, #3135 phase P1): partition, launch SGPR
// s3 and launch VGPRs v0..v8. The Kena arm uses that title's recorded registers
// (KENA_STATUS.md: VGT_GS_ONCHIP_CNTL 0x10020040, GE_CNTL 0x8040, 192 / 3 / ITEMSIZE 4) and the
// LUT producer's draw (a 4-vertex strip, 32 instances). The indexed arms (#3135 P6) are the shapes
// Kena submits past New Game: triangle lists of 6 or 18 indices, instanced.
#include "gpu/execute/ngg_subgroup_plan.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <utility>
#include <vector>

using namespace prosper::gpu;

namespace {

NggSubgroupLimits kena_limits() {
    return decode_ngg_subgroup_limits(0x10020040u, 0x8040u, 192u, 3u, 4u);
}

TEST(NggSubgroupPlan, DecodesTheRecordedRegisters) {
    const NggSubgroupLimits l = kena_limits();
    EXPECT_EQ(l.es_verts_per_subgroup, 64u);
    EXPECT_EQ(l.gs_prims_per_subgroup, 64u);
    EXPECT_EQ(l.prim_group_size, 64u);
    EXPECT_EQ(l.vert_group_size, 64u);
    EXPECT_EQ(l.max_out_verts_per_subgroup, 192u);
    EXPECT_EQ(l.gs_max_vert_out, 3u);
    EXPECT_EQ(l.esgs_item_size, 4u);
    // GE_MAX_OUTPUT_PER_SUBGROUP.MAX_VERTS_PER_SUBGROUP is bits [9:0]: bit 10 is not part of it.
    EXPECT_EQ(decode_ngg_subgroup_limits(0, 0, 192u | (1u << 10), 0, 0).max_out_verts_per_subgroup,
              192u);
}

TEST(NggSubgroupPlan, KenaLutStripIsOneSubgroupPerInstance) {
    NggDrawShape draw;
    draw.topology = NggInputTopology::TriangleStrip;
    draw.vertex_count = 4;
    draw.instance_count = 32;
    const NggSubgroupPlan plan = plan_ngg_subgroups(draw, kena_limits());
    ASSERT_TRUE(plan.ok()) << plan.refusal;
    ASSERT_EQ(plan.subgroups.size(), 32u) << "instances are never packed";
    for (uint32_t i = 0; i < 32u; ++i) {
        const NggSubgroup& s = plan.subgroups[i];
        EXPECT_EQ(s.instance, i);
        EXPECT_EQ(s.first_prim, 0u);
        EXPECT_EQ(s.es_vertex, (std::vector<uint32_t>{0, 1, 2, 3}));
        EXPECT_EQ(s.prim_slot, (std::vector<uint32_t>{0, 1, 2, 1, 2, 3}));
        EXPECT_EQ(s.waves, 1u) << "max(4 ES, 2 GS, 2 x 3 output) = 6 threads";
    }
    const NggSubgroup& s = plan.subgroups[5];
    EXPECT_EQ(ngg_merged_wave_info(s, 0), (1u << 28) | (2u << 8) | 4u);
    const NggLaneLaunch lane0 = ngg_lane_launch(s, kena_limits(), 0, 0);
    EXPECT_EQ(lane0.v[0], 0u | (4u << 16)) << "slots 0,1 scaled by ITEMSIZE";
    EXPECT_EQ(lane0.v[1], 8u) << "slot 2 x 4";
    EXPECT_EQ(lane0.v[2], 0u);
    EXPECT_EQ(lane0.v[5], 0u);
    EXPECT_EQ(lane0.v[8], 5u) << "InstanceID";
    const NggLaneLaunch lane1 = ngg_lane_launch(s, kena_limits(), 0, 1);
    EXPECT_EQ(lane1.v[0], 4u | (8u << 16));
    EXPECT_EQ(lane1.v[1], 12u);
    EXPECT_EQ(lane1.v[2], 1u) << "PrimitiveID";
    NggDrawShape offset = draw;
    offset.first_vertex = 100;
    const NggSubgroupPlan offset_plan = plan_ngg_subgroups(offset, kena_limits());
    ASSERT_TRUE(offset_plan.ok());
    const NggLaneLaunch lane3 = ngg_lane_launch(offset_plan.subgroups[5], kena_limits(), 0, 3);
    EXPECT_EQ(lane3.v[0], 0u) << "lane 3 is an ES thread only";
    EXPECT_EQ(lane3.v[5], 103u) << "VertexID includes first_vertex";
    const NggLaneLaunch lane9 = ngg_lane_launch(s, kena_limits(), 0, 9);
    for (uint32_t r = 0; r < 9u; ++r) EXPECT_EQ(lane9.v[r], 0u) << "v" << r << " of an idle lane";
}

// Astro Bot's particles: each point is one ES vertex and one GS thread, and the thread finds its
// vertex's offset alone in v0[15:0].
TEST(NggSubgroupPlan, APointIsOneVertexAndOnePrimitive) {
    NggDrawShape draw;
    draw.topology = NggInputTopology::PointList;
    draw.vertex_count = 70;
    const NggSubgroupPlan plan = plan_ngg_subgroups(draw, kena_limits());
    ASSERT_TRUE(plan.ok()) << plan.refusal;
    ASSERT_EQ(plan.subgroups.size(), 2u) << "64 points, then 6";
    const NggSubgroup& s = plan.subgroups[1];
    EXPECT_EQ(s.first_prim, 64u);
    EXPECT_EQ(s.es_threads(), 6u);
    EXPECT_EQ(s.gs_threads(), 6u);
    const NggLaneLaunch lane = ngg_lane_launch(s, kena_limits(), 0, 2);
    EXPECT_EQ(lane.v[0], 8u) << "slot 2 x ITEMSIZE 4, no second vertex";
    EXPECT_EQ(lane.v[1], 0u) << "no third vertex";
    EXPECT_EQ(lane.v[2], 66u) << "PrimitiveID";
    EXPECT_EQ(lane.v[5], 66u) << "VertexID";
    // An index buffer names the vertex; a repeated one runs on one ES lane.
    draw.vertex_count = 3;
    draw.indices = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{9, 4, 9});
    const NggSubgroupPlan indexed = plan_ngg_subgroups(draw, kena_limits());
    ASSERT_TRUE(indexed.ok()) << indexed.refusal;
    ASSERT_EQ(indexed.subgroups.size(), 1u);
    EXPECT_EQ(indexed.subgroups[0].es_vertex, (std::vector<uint32_t>{9, 4}));
    EXPECT_EQ(indexed.subgroups[0].prim_slot, (std::vector<uint32_t>{0, 0, 0, 1, 0, 0, 0, 0, 0}));
}

TEST(NggSubgroupPlan, EveryInputPrimitiveAppearsOnceInOrderWithinLimits) {
    NggDrawShape draw;
    draw.vertex_count = 3000;   // a 1,000-triangle list
    draw.instance_count = 2;
    const NggSubgroupLimits limits = kena_limits();
    const NggSubgroupPlan plan = plan_ngg_subgroups(draw, limits);
    ASSERT_TRUE(plan.ok()) << plan.refusal;
    for (uint32_t instance = 0; instance < 2u; ++instance) {
        uint32_t next_prim = 0;
        for (const NggSubgroup& s : plan.subgroups) {
            if (s.instance != instance) continue;
            EXPECT_EQ(s.first_prim, next_prim) << "subgroups continue the primitive sequence";
            ASSERT_LE(s.gs_threads(), 64u);
            ASSERT_LE(s.es_threads(), 64u);
            ASSERT_LE(s.gs_threads() * limits.gs_max_vert_out, limits.max_out_verts_per_subgroup);
            for (uint32_t p = 0; p < s.gs_threads(); ++p)
                for (uint32_t k = 0; k < 3u; ++k)
                    EXPECT_EQ(s.es_vertex[s.prim_slot[3u * p + k]], 3u * (next_prim + p) + k)
                        << "slot -> vertex is the input primitive's own vertex";
            next_prim += s.gs_threads();
        }
        EXPECT_EQ(next_prim, 1000u) << "every primitive exactly once";
    }
}

TEST(NggSubgroupPlan, SubgroupsCloseAtEachLimit) {
    NggDrawShape list;
    list.vertex_count = 3u * 100u;
    // GS_PRIMS_PER_SUBGRP = 10 (and ES large): 100 prims -> 10 subgroups of 10.
    NggSubgroupLimits by_prims = kena_limits();
    by_prims.gs_prims_per_subgroup = 10;
    by_prims.es_verts_per_subgroup = by_prims.vert_group_size = 64;
    const auto a = plan_ngg_subgroups(list, by_prims);
    ASSERT_TRUE(a.ok());
    EXPECT_EQ(a.subgroups.size(), 10u);
    // ES_VERTS_PER_SUBGRP = 9: a list primitive brings 3 new vertices -> 3 prims per subgroup.
    NggSubgroupLimits by_verts = kena_limits();
    by_verts.es_verts_per_subgroup = 9;
    const auto b = plan_ngg_subgroups(list, by_verts);
    ASSERT_TRUE(b.ok());
    EXPECT_EQ(b.subgroups.size(), 34u);   // ceil(100 / 3)
    EXPECT_EQ(b.subgroups[0].es_threads(), 9u);
    // Output vertices: GS_MAX_VERT_OUT 3 and 30 output slots -> 10 prims per subgroup.
    NggSubgroupLimits by_output = kena_limits();
    by_output.max_out_verts_per_subgroup = 30;
    const auto c = plan_ngg_subgroups(list, by_output);
    ASSERT_TRUE(c.ok());
    EXPECT_EQ(c.subgroups.size(), 10u);
    // A strip shares vertices: 8 ES vertices hold 6 strip triangles.
    NggDrawShape strip;
    strip.topology = NggInputTopology::TriangleStrip;
    strip.vertex_count = 20;
    NggSubgroupLimits strip_verts = kena_limits();
    strip_verts.es_verts_per_subgroup = 8;
    const auto d = plan_ngg_subgroups(strip, strip_verts);
    ASSERT_TRUE(d.ok());
    EXPECT_EQ(d.subgroups[0].gs_threads(), 6u);
    EXPECT_EQ(d.subgroups[0].es_threads(), 8u);
}

TEST(NggSubgroupPlan, EveryOutputVertexHasALane) {
    NggDrawShape list;
    list.vertex_count = 3u * 64u;
    const auto plan = plan_ngg_subgroups(list, kena_limits());
    ASSERT_TRUE(plan.ok());
    ASSERT_EQ(plan.subgroups.size(), 4u) << "64 ES vertices hold 21 list triangles: 21+21+21+1";
    const NggSubgroup& s = plan.subgroups[0];
    EXPECT_EQ(s.gs_threads(), 21u);
    EXPECT_EQ(s.waves, 1u) << "max(63, 21, 63) threads";
    // A strip packs 62 triangles into 64 vertices: 62 x 3 = 186 output slots -> 3 waves.
    NggDrawShape strip;
    strip.topology = NggInputTopology::TriangleStrip;
    strip.vertex_count = 64;
    const auto wide = plan_ngg_subgroups(strip, kena_limits());
    ASSERT_TRUE(wide.ok());
    ASSERT_EQ(wide.subgroups.size(), 1u);
    EXPECT_EQ(wide.subgroups[0].waves, 3u);
    EXPECT_EQ(ngg_merged_wave_info(wide.subgroups[0], 0), (3u << 28) | (62u << 8) | 64u);
    EXPECT_EQ(ngg_merged_wave_info(wide.subgroups[0], 1), (3u << 28) | (1u << 24));
    EXPECT_EQ(ngg_merged_wave_info(wide.subgroups[0], 2), (3u << 28) | (2u << 24));
}

TEST(NggSubgroupPlan, RefusesWhatItCannotModel) {
    NggDrawShape list;
    list.vertex_count = 3u * 64u;
    NggSubgroupLimits tiny = kena_limits();
    tiny.es_verts_per_subgroup = 2;
    EXPECT_EQ(plan_ngg_subgroups(list, tiny).refusal, "ngg-limits-unusable");
    NggSubgroupLimits no_item = kena_limits();
    no_item.esgs_item_size = 0;
    EXPECT_EQ(plan_ngg_subgroups(list, no_item).refusal, "ngg-limits-unusable");
    // A vertex offset (ES lane x ITEMSIZE) must fit v0's 16-bit halves: with 64 ES lanes the largest
    // is 63 x ITEMSIZE, so 1040 (65,520) fits and 1041 (65,583) would spill into the next half.
    NggSubgroupLimits fits = kena_limits();
    fits.esgs_item_size = 1040;
    EXPECT_TRUE(plan_ngg_subgroups(list, fits).ok());
    NggSubgroupLimits spills = kena_limits();
    spills.esgs_item_size = 1041;
    EXPECT_EQ(plan_ngg_subgroups(list, spills).refusal, "ngg-limits-unusable");
    NggSubgroupLimits grouping_off = kena_limits();
    grouping_off.vert_group_size = 256;   // radv: vertex grouping off
    EXPECT_TRUE(plan_ngg_subgroups(list, grouping_off).ok());
    NggSubgroupLimits tess = kena_limits();
    tess.vert_group_size = 0;
    EXPECT_EQ(plan_ngg_subgroups(list, tess).refusal, "ngg-limits-unusable");
    NggSubgroupLimits no_out = kena_limits();
    no_out.max_out_verts_per_subgroup = 2;   // below GS_MAX_VERT_OUT: no primitive fits
    EXPECT_EQ(plan_ngg_subgroups(list, no_out).refusal, "ngg-limits-unusable");
    NggDrawShape strip;
    strip.topology = NggInputTopology::TriangleStrip;
    strip.vertex_count = 64;
    NggSubgroupBudget narrow;
    narrow.max_waves_per_subgroup = 2;
    const auto too_wide = plan_ngg_subgroups(strip, kena_limits(), narrow);
    EXPECT_EQ(too_wide.refusal, "ngg-subgroup-too-wide");
    EXPECT_TRUE(too_wide.subgroups.empty()) << "a refused plan carries no partial subgroups";
    NggSubgroupBudget few;
    few.max_subgroups = 2;
    EXPECT_EQ(plan_ngg_subgroups(list, kena_limits(), few).refusal, "ngg-subgroup-plan-budget");
}

TEST(NggSubgroupPlan, NothingToDrawIsAnEmptyPlan) {
    NggDrawShape strip;
    strip.topology = NggInputTopology::TriangleStrip;
    strip.vertex_count = 2;
    const auto plan = plan_ngg_subgroups(strip, kena_limits());
    EXPECT_TRUE(plan.ok());
    EXPECT_TRUE(plan.subgroups.empty());
    NggDrawShape none;
    none.vertex_count = 3;
    none.instance_count = 0;
    EXPECT_TRUE(plan_ngg_subgroups(none, kena_limits()).subgroups.empty());
}

// ---- Indexed draws (#3135 P6) ---------------------------------------------------------------------

std::shared_ptr<const std::vector<uint32_t>> indices(std::vector<uint32_t> values) {
    return std::make_shared<const std::vector<uint32_t>>(std::move(values));
}

// One quad as two triangles whose corners are SCATTERED vertex indices, 3 instances. Each index
// value runs on exactly one ES lane (6 references, 4 lanes), in first-use order, and VertexID is
// the index value: a planner reading positions instead of values would run vertices 0..5.
TEST(NggSubgroupPlan, IndexedListRunsEachIndexValueOnceWithItsValueAsVertexId) {
    NggDrawShape draw;
    draw.indices = indices({6, 1, 4, 4, 1, 3});
    draw.vertex_count = 6;
    draw.instance_count = 3;
    draw.first_vertex = 1000;
    const NggSubgroupPlan plan = plan_ngg_subgroups(draw, kena_limits());
    ASSERT_TRUE(plan.ok()) << plan.refusal;
    ASSERT_EQ(plan.subgroups.size(), 3u) << "one subgroup per instance, never packed";
    for (uint32_t i = 0; i < 3u; ++i) {
        const NggSubgroup& s = plan.subgroups[i];
        EXPECT_EQ(s.instance, i);
        EXPECT_EQ(s.es_vertex, (std::vector<uint32_t>{6, 1, 4, 3})) << "deduplicated by value";
        EXPECT_EQ(s.prim_slot, (std::vector<uint32_t>{0, 1, 2, 2, 1, 3}));
        EXPECT_EQ(ngg_merged_wave_info(s, 0), (1u << 28) | (2u << 8) | 4u)
            << "4 ES threads, 2 GS threads";
    }
    const NggSubgroup& s = plan.subgroups[2];
    const uint32_t expect_vertex[4] = {1006, 1001, 1004, 1003};
    for (uint32_t lane = 0; lane < 4u; ++lane) {
        const NggLaneLaunch l = ngg_lane_launch(s, kena_limits(), 0, lane);
        EXPECT_EQ(l.v[5], expect_vertex[lane]) << "lane " << lane << ": first_vertex + index";
        EXPECT_EQ(l.v[8], 2u) << "InstanceID";
    }
    const NggLaneLaunch prim1 = ngg_lane_launch(s, kena_limits(), 0, 1);
    EXPECT_EQ(prim1.v[0], (2u * 4u) | ((1u * 4u) << 16)) << "triangle 1 is lanes 2,1,3";
    EXPECT_EQ(prim1.v[1], 3u * 4u);
    EXPECT_EQ(ngg_lane_launch(s, kena_limits(), 0, 4).v[5], 0u) << "no fifth ES lane";
}

// Deduplication is not cosmetic: it decides the partition. A 64-triangle strip expanded into a
// LIST of 192 indices references only 66 vertices. By value, 62 triangles share 64 ES lanes (one
// subgroup) and the last 2 take a second; counting every reference would fit 21 per subgroup.
TEST(NggSubgroupPlan, IndexedDeduplicationDecidesThePartition) {
    std::vector<uint32_t> values;
    for (uint32_t p = 0; p < 64u; ++p) values.insert(values.end(), {p, p + 1u, p + 2u});
    NggDrawShape draw;
    draw.indices = indices(values);
    draw.vertex_count = static_cast<uint32_t>(values.size());
    const NggSubgroupPlan plan = plan_ngg_subgroups(draw, kena_limits());
    ASSERT_TRUE(plan.ok()) << plan.refusal;
    ASSERT_EQ(plan.subgroups.size(), 2u);
    EXPECT_EQ(plan.subgroups[0].gs_threads(), 62u);
    EXPECT_EQ(plan.subgroups[0].es_threads(), 64u);
    EXPECT_EQ(plan.subgroups[0].waves, 3u) << "62 x 3 output vertices";
    EXPECT_EQ(plan.subgroups[1].first_prim, 62u);
    EXPECT_EQ(plan.subgroups[1].es_vertex, (std::vector<uint32_t>{62, 63, 64, 65}));
    uint32_t next_prim = 0;
    for (const NggSubgroup& s : plan.subgroups) {
        for (uint32_t p = 0; p < s.gs_threads(); ++p)
            for (uint32_t k = 0; k < 3u; ++k)
                EXPECT_EQ(s.es_vertex[s.prim_slot[3u * p + k]], values[3u * (next_prim + p) + k])
                    << "slot -> vertex is the input primitive's own index";
        next_prim += s.gs_threads();
    }
    EXPECT_EQ(next_prim, 64u);
}

// Scattered indices, far apart and colliding in any small table: each subgroup lists its vertices
// once, in first-use order, and closes exactly where a primitive's new vertices no longer fit.
TEST(NggSubgroupPlan, ScatteredIndicesPartitionLikeAPlainSearch) {
    std::vector<uint32_t> values;
    constexpr uint32_t kTriangles = 4000;
    values.reserve(size_t{kTriangles} * 3u);
    uint32_t state = 12345;
    for (uint32_t i = 0; i < kTriangles * 3u; ++i) {
        state = state * 1664525u + 1013904223u;
        const uint32_t near = (i / 3u) % 700u + (state >> 28u);
        values.push_back((state >> 20u) % 3u == 0 ? near << 12u : near);
    }
    NggDrawShape draw;
    draw.indices = indices(values);
    draw.vertex_count = static_cast<uint32_t>(values.size());
    const NggSubgroupPlan plan = plan_ngg_subgroups(draw, kena_limits());
    ASSERT_TRUE(plan.ok()) << plan.refusal;

    size_t at = 0;
    for (const NggSubgroup& subgroup : plan.subgroups) {
        std::vector<uint32_t> seen;
        const size_t end = at + subgroup.prim_slot.size();
        ASSERT_LE(end, values.size());
        for (size_t i = at; i < end; ++i) {
            auto found = std::find(seen.begin(), seen.end(), values[i]);
            if (found == seen.end()) found = seen.insert(seen.end(), values[i]);
            ASSERT_EQ(subgroup.prim_slot[i - at], static_cast<uint32_t>(found - seen.begin()));
        }
        ASSERT_EQ(subgroup.es_vertex, seen);
        if (end < values.size() && subgroup.gs_threads() < kena_limits().gs_prims_per_subgroup) {
            std::set<uint32_t> with_next(seen.begin(), seen.end());
            with_next.insert({values[end], values[end + 1], values[end + 2]});
            EXPECT_GT(with_next.size(), kena_limits().es_verts_per_subgroup);
        }
        at = end;
    }
    EXPECT_EQ(at, values.size());
}

// A degenerate primitive (a repeated index) runs its vertex once; an indexed STRIP maps strip
// positions through the index buffer; a partial trailing list primitive is dropped as on hardware.
TEST(NggSubgroupPlan, IndexedDegenerateStripAndPartialPrimitives) {
    NggDrawShape degenerate;
    degenerate.indices = indices({2, 2, 5});
    degenerate.vertex_count = 3;
    const auto a = plan_ngg_subgroups(degenerate, kena_limits());
    ASSERT_TRUE(a.ok());
    ASSERT_EQ(a.subgroups.size(), 1u);
    EXPECT_EQ(a.subgroups[0].es_vertex, (std::vector<uint32_t>{2, 5}));
    EXPECT_EQ(a.subgroups[0].prim_slot, (std::vector<uint32_t>{0, 0, 1}));

    NggDrawShape strip;
    strip.topology = NggInputTopology::TriangleStrip;
    strip.indices = indices({10, 11, 12, 13});
    strip.vertex_count = 4;
    const auto b = plan_ngg_subgroups(strip, kena_limits());
    ASSERT_TRUE(b.ok());
    ASSERT_EQ(b.subgroups.size(), 1u);
    EXPECT_EQ(b.subgroups[0].es_vertex, (std::vector<uint32_t>{10, 11, 12, 13}));
    EXPECT_EQ(b.subgroups[0].prim_slot, (std::vector<uint32_t>{0, 1, 2, 1, 2, 3}));

    NggDrawShape partial;
    partial.indices = indices({7, 8, 9, 7, 8});
    partial.vertex_count = 5;
    const auto c = plan_ngg_subgroups(partial, kena_limits());
    ASSERT_TRUE(c.ok());
    ASSERT_EQ(c.subgroups.size(), 1u);
    EXPECT_EQ(c.subgroups[0].gs_threads(), 1u) << "5 indices are one triangle";
}

TEST(NggSubgroupPlan, IndexedShapeRefusals) {
    NggDrawShape draw;
    draw.indices = indices({0, 1, 2, 2, 1, 3});
    draw.vertex_count = 4;   // the stale non-indexed count, not the index count
    EXPECT_EQ(plan_ngg_subgroups(draw, kena_limits()).refusal, "ngg-index-count-mismatch");
    draw.vertex_count = 6;
    EXPECT_TRUE(plan_ngg_subgroups(draw, kena_limits()).ok());
    // The budget counts every instance's subgroups, and a refused plan carries none.
    draw.instance_count = 41;
    NggSubgroupBudget budget;
    budget.max_subgroups = 41;
    EXPECT_EQ(plan_ngg_subgroups(draw, kena_limits(), budget).subgroups.size(), 41u);
    budget.max_subgroups = 40;
    const auto refused = plan_ngg_subgroups(draw, kena_limits(), budget);
    EXPECT_EQ(refused.refusal, "ngg-subgroup-plan-budget");
    EXPECT_TRUE(refused.subgroups.empty());
}

// #3135 P7: NGG without a GS. Kena's culling VS registers: onchip 0x10020040 (64 ES verts, 64 prims),
// GE_CNTL 0x8040, GE_MAX_OUTPUT_PER_SUBGROUP 64, GS_MAX_VERT_OUT 0, ITEMSIZE 4. A merged reading of
// the same registers has no usable primitive limit (64 output vertices / 0 per primitive); the
// VS-only partition bounds primitives by GS_PRIMS_PER_SUBGRP and PRIM_GRP_SIZE, ES vertices by the
// output limit too, and a subgroup has max(es, prims) threads.
NggSubgroupLimits kena_vs_only_limits() {
    NggSubgroupLimits l = decode_ngg_subgroup_limits(0x10020040u, 0x8040u, 0x40u, 0u, 4u);
    l.vs_only = true;
    return l;
}

TEST(NggSubgroupPlan, VsOnlyPartitionIgnoresTheGsOutputLimit) {
    NggSubgroupLimits merged = kena_vs_only_limits();
    merged.vs_only = false;
    NggDrawShape list;
    list.topology = NggInputTopology::TriangleList;
    list.vertex_count = 3u * 100u;   // 100 disjoint triangles: 300 unique vertices
    EXPECT_EQ(plan_ngg_subgroups(list, merged).refusal, "ngg-limits-unusable")
        << "control: read as merged, GS_MAX_VERT_OUT 0 leaves no primitive limit";

    const NggSubgroupPlan plan = plan_ngg_subgroups(list, kena_vs_only_limits());
    ASSERT_TRUE(plan.ok()) << plan.refusal;
    // 64 ES vertices per subgroup: 21 whole triangles (63 vertices) each, so ceil(100 / 21) = 5.
    ASSERT_EQ(plan.subgroups.size(), 5u);
    uint32_t prims = 0;
    for (const NggSubgroup& s : plan.subgroups) {
        EXPECT_LE(s.es_threads(), 64u);
        EXPECT_LE(s.gs_threads(), 64u);
        EXPECT_EQ(s.waves, 1u) << "max(es, prims) threads, not prims x GS_MAX_VERT_OUT";
        prims += s.gs_threads();
    }
    EXPECT_EQ(prims, 100u);
    EXPECT_EQ(plan.subgroups[0].gs_threads(), 21u);

    // A strip adds one vertex per primitive, so the 64 ES vertices bind before the 64 primitives.
    NggDrawShape strip;
    strip.topology = NggInputTopology::TriangleStrip;
    strip.vertex_count = 130;   // 128 primitives
    const NggSubgroupPlan strips = plan_ngg_subgroups(strip, kena_vs_only_limits());
    ASSERT_TRUE(strips.ok()) << strips.refusal;
    ASSERT_EQ(strips.subgroups.size(), 3u) << "62 prims (64 vertices), then 62, then 4";
    EXPECT_EQ(strips.subgroups[0].es_threads(), 64u);
    EXPECT_EQ(strips.subgroups[0].gs_threads(), 62u);
}

// The output limit bounds ES vertices only for a VS-only draw: with it below the onchip ES limit,
// a subgroup holds at most that many vertices.
TEST(NggSubgroupPlan, VsOnlyOutputLimitBoundsEsVertices) {
    NggSubgroupLimits limits = kena_vs_only_limits();
    limits.max_out_verts_per_subgroup = 30u;
    NggDrawShape list;
    list.topology = NggInputTopology::TriangleList;
    list.vertex_count = 3u * 20u;
    const NggSubgroupPlan plan = plan_ngg_subgroups(list, limits);
    ASSERT_TRUE(plan.ok()) << plan.refusal;
    for (const NggSubgroup& s : plan.subgroups) EXPECT_LE(s.es_threads(), 30u);
    EXPECT_EQ(plan.subgroups[0].gs_threads(), 10u);
}

}   // namespace

// #4808: a Wave32 passthrough VS-only draw (Yakuza Kiwami's GS_W32_EN | PRIMGEN_PASSTHRU_EN). 40
// triangles over 40 distinct vertices (a strip of 42) fill two 32-lane waves: s3 counts each wave's
// share of 32, s2 the subgroup totals, and v0 is the packed PRIM form of the three subgroup-thread
// indices with v1 left empty. The same draw at Wave64 needs one wave, which is the control that
// the width, not the thread count alone, decides the waves.
TEST(NggSubgroupPlan, Wave32PassthroughSplitsWavesAtThirtyTwoAndPacksThePrimitive) {
    NggSubgroupLimits limits = decode_ngg_subgroup_limits(0x10020040u, 0x8040u, 0x40u, 0u, 0u);
    limits.vs_only = true;
    limits.wave_lanes = 32;
    limits.passthrough = true;   // ITEMSIZE 0 is fine: passthrough indices are not scaled
    NggDrawShape draw;
    draw.topology = NggInputTopology::TriangleStrip;
    draw.vertex_count = 42;
    const NggSubgroupPlan plan = plan_ngg_subgroups(draw, limits);
    ASSERT_TRUE(plan.ok()) << plan.refusal;
    ASSERT_EQ(plan.subgroups.size(), 1u);
    const NggSubgroup& s = plan.subgroups[0];
    EXPECT_EQ(s.es_threads(), 42u);
    EXPECT_EQ(s.gs_threads(), 40u);
    EXPECT_EQ(s.waves, 2u);
    EXPECT_EQ(ngg_merged_wave_info(s, 0, 32), (2u << 28) | (32u << 8) | 32u);
    EXPECT_EQ(ngg_merged_wave_info(s, 1, 32), (2u << 28) | (1u << 24) | (8u << 8) | 10u);
    EXPECT_EQ(ngg_group_info(s), (42u << 12) | (40u << 22));
    const NggLaneLaunch t33 = ngg_lane_launch(s, limits, 1, 1);   // thread 33: triangle 33
    EXPECT_EQ(t33.v[0], 33u | 34u << 10 | 35u << 20);
    EXPECT_EQ(t33.v[1], 0u);
    EXPECT_EQ(t33.v[2], 33u) << "PrimitiveID";
    EXPECT_EQ(t33.v[5], 33u) << "VertexID";
    const NggLaneLaunch t41 = ngg_lane_launch(s, limits, 1, 9);
    EXPECT_EQ(t41.v[0], 0u) << "no primitive past the 40th";
    EXPECT_EQ(t41.v[5], 41u);

    NggSubgroupLimits wave64 = limits;
    wave64.wave_lanes = 64;
    EXPECT_EQ(plan_ngg_subgroups(draw, wave64).subgroups.at(0).waves, 1u);
    NggSubgroupLimits offsets = limits;
    offsets.passthrough = false;
    EXPECT_EQ(plan_ngg_subgroups(draw, offsets).refusal, "ngg-limits-unusable")
        << "control: without passthrough the offsets need an ITEMSIZE";
}
