// ngg_subgroup_plan.cpp -- see ngg_subgroup_plan.hpp.
#include "gpu/execute/ngg_subgroup_plan.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace prosper::gpu {

NggSubgroupLimits decode_ngg_subgroup_limits(uint32_t vgt_gs_onchip_cntl, uint32_t ge_cntl,
                                             uint32_t ge_max_output_per_subgroup,
                                             uint32_t vgt_gs_max_vert_out,
                                             uint32_t vgt_esgs_ring_itemsize) {
    NggSubgroupLimits limits;
    limits.es_verts_per_subgroup = vgt_gs_onchip_cntl & 0x7ffu;
    limits.gs_prims_per_subgroup = (vgt_gs_onchip_cntl >> 11) & 0x7ffu;
    limits.prim_group_size = ge_cntl & 0x1ffu;
    limits.vert_group_size = (ge_cntl >> 9) & 0x1ffu;
    limits.max_out_verts_per_subgroup = ge_max_output_per_subgroup & 0x3ffu;
    limits.gs_max_vert_out = vgt_gs_max_vert_out & 0x7ffu;
    limits.esgs_item_size = vgt_esgs_ring_itemsize & 0x7fffu;
    return limits;
}

namespace {

uint32_t prims_per_instance(const NggDrawShape& draw) {
    if (draw.topology == NggInputTopology::PointList) return draw.vertex_count;
    if (draw.topology == NggInputTopology::TriangleList) return draw.vertex_count / 3u;
    return draw.vertex_count >= 3u ? draw.vertex_count - 2u : 0u;
}

// The input vertices of instance-local primitive `p`, in input order: positions in the
// vertex stream, mapped through the index buffer for an indexed draw. A strip's odd triangles are
// kept in natural order (p, p+1, p+2); whether the hardware swaps them for the GS is open question 3
// on #3135, so admission accepts strips only where the order cannot matter.
// A point names its vertex three times.
std::array<uint32_t, 3> prim_vertices(const NggDrawShape& draw, uint32_t p) {
    std::array<uint32_t, 3> at{p, p, p};
    if (draw.topology == NggInputTopology::TriangleList)
        at = {3u * p, 3u * p + 1u, 3u * p + 2u};
    else if (draw.topology == NggInputTopology::TriangleStrip)
        at = {p, p + 1u, p + 2u};
    if (draw.indices)
        for (uint32_t& v : at) v = (*draw.indices)[v];
    return at;
}

// The ES lane of each vertex in the subgroup being filled. A subgroup has at most 2047 ES threads
// (an 11-bit limit), so the table stays at most half full.
class VertexLanes {
public:
    static constexpr uint32_t kNone = UINT32_MAX;

    uint32_t find(uint32_t vertex) const {
        const Entry& entry = entries_[slot(vertex)];
        return entry.subgroup == subgroup_ ? entry.lane : kNone;
    }
    void insert(uint32_t vertex, uint32_t lane) {
        entries_[slot(vertex)] = {vertex, lane, subgroup_};
    }
    void next_subgroup() { ++subgroup_; }

private:
    struct Entry {
        uint32_t vertex = 0;
        uint32_t lane = 0;
        uint32_t subgroup = 0;
    };
    static constexpr uint32_t kBits = 12;

    uint32_t slot(uint32_t vertex) const {
        uint32_t at = (vertex * 0x9E3779B1u) >> (32u - kBits);
        while (entries_[at].subgroup == subgroup_ && entries_[at].vertex != vertex)
            at = (at + 1u) & ((1u << kBits) - 1u);
        return at;
    }

    std::array<Entry, 1u << kBits> entries_{};
    uint32_t subgroup_ = 1;
};

uint32_t threads_of(const NggSubgroup& s, const NggSubgroupLimits& limits) {
    if (limits.vs_only) return std::max(s.es_threads(), s.gs_threads());
    return std::max({s.es_threads(), s.gs_threads(), s.gs_threads() * limits.gs_max_vert_out});
}

}  // namespace

NggSubgroupPlan plan_ngg_subgroups(const NggDrawShape& draw, const NggSubgroupLimits& limits,
                                   const NggSubgroupBudget& budget) {
    NggSubgroupPlan plan;
    const uint32_t prim_limit =
        limits.vs_only ? std::min(limits.gs_prims_per_subgroup, limits.prim_group_size)
                       : std::min({limits.gs_prims_per_subgroup, limits.prim_group_size,
                                   limits.gs_max_vert_out
                                       ? limits.max_out_verts_per_subgroup / limits.gs_max_vert_out
                                       : 0u});
    uint32_t es_limit = limits.vert_group_size == 256u
                            ? limits.es_verts_per_subgroup
                            : std::min(limits.es_verts_per_subgroup, limits.vert_group_size);
    // Without a GS the exported vertices are the ES vertices themselves.
    if (limits.vs_only) es_limit = std::min(es_limit, limits.max_out_verts_per_subgroup);
    const bool points = draw.topology == NggInputTopology::PointList;
    const uint32_t lanes = limits.wave_lanes;
    const uint32_t max_waves = std::min(
        lanes == 32u ? budget.max_waves_per_subgroup * 2u : budget.max_waves_per_subgroup, 15u);
    // A primitive must fit, and a vertex offset (lane x ITEMSIZE) must fit its 16-bit field. A
    // passed-through primitive carries subgroup-thread indices instead (9-bit PRIM fields), and s2
    // carries both subgroup counts in 9 bits: a subgroup above 511 of either is refused when it
    // closes (ngg-subgroup-too-wide), which the default 256-thread budget never reaches.
    const bool offsets_fit =
        limits.passthrough ||
        (limits.esgs_item_size != 0 && (es_limit - 1u) * limits.esgs_item_size <= 0xffffu);
    if ((lanes != 32u && lanes != 64u) || prim_limit == 0 || es_limit < (points ? 1u : 3u) ||
        !offsets_fit) {
        plan.refusal = "ngg-limits-unusable";
        return plan;
    }
    if (draw.indices && draw.indices->size() != draw.vertex_count) {
        plan.refusal = "ngg-index-count-mismatch";
        return plan;
    }
    const uint32_t prims = prims_per_instance(draw);
    if (prims == 0 || draw.instance_count == 0) return plan;   // nothing to draw

    // Instance 0's partition. Every instance has the same primitives and the planner never packs
    // instances, so the others differ only in InstanceID.
    std::vector<NggSubgroup> one;
    NggSubgroup current;
    current.first_vertex = draw.first_vertex;
    VertexLanes lanes_of;
    const auto close = [&]() -> bool {
        if (current.prim_slot.empty()) return true;
        const uint32_t threads = threads_of(current, limits);
        current.waves = (threads + lanes - 1u) / lanes;
        if (current.waves > max_waves || current.es_threads() > 0x1ffu ||
            current.gs_threads() > 0x1ffu) {
            plan.refusal = "ngg-subgroup-too-wide";
            return false;
        }
        if (one.size() >= budget.max_subgroups) {
            plan.refusal = "ngg-subgroup-plan-budget";
            return false;
        }
        one.push_back(std::move(current));
        return true;
    };
    for (uint32_t p = 0; p < prims; ++p) {
        const auto verts = prim_vertices(draw, p);
        uint32_t added = 0;
        for (uint32_t k = 0; k < 3u; ++k) {
            const bool seen = lanes_of.find(verts[k]) != VertexLanes::kNone;
            // A vertex repeated inside one primitive counts once.
            const bool repeated =
                (k >= 1u && verts[k] == verts[0]) || (k == 2u && verts[2] == verts[1]);
            if (!seen && !repeated) ++added;
        }
        if (current.gs_threads() + 1u > prim_limit || current.es_threads() + added > es_limit) {
            if (!close()) return plan;
            current = NggSubgroup{};
            current.first_vertex = draw.first_vertex;
            lanes_of.next_subgroup();
        }
        if (current.prim_slot.empty()) current.first_prim = p;
        for (uint32_t v : verts) {
            uint32_t lane = lanes_of.find(v);
            if (lane == VertexLanes::kNone) {
                lane = current.es_threads();
                current.es_vertex.push_back(v);
                lanes_of.insert(v, lane);
            }
            current.prim_slot.push_back(lane);
        }
        if (points) std::fill(current.prim_slot.end() - 2, current.prim_slot.end(), 0u);
    }
    if (!close()) return plan;

    if (uint64_t{one.size()} * draw.instance_count > budget.max_subgroups) {
        plan.refusal = "ngg-subgroup-plan-budget";
        return plan;
    }
    plan.subgroups.reserve(one.size() * draw.instance_count);
    for (uint32_t instance = 0; instance < draw.instance_count; ++instance)
        for (const NggSubgroup& subgroup : one) {
            plan.subgroups.push_back(subgroup);
            plan.subgroups.back().instance = instance;
        }
    return plan;
}

uint32_t ngg_merged_wave_info(const NggSubgroup& subgroup, uint32_t wave, uint32_t wave_lanes) {
    const auto in_wave = [&](uint32_t threads) {
        const uint32_t base = wave * wave_lanes;
        return threads > base ? std::min(threads - base, wave_lanes) : 0u;
    };
    return (subgroup.waves & 0xfu) << 28 | (wave & 0xfu) << 24 |
           (in_wave(subgroup.gs_threads()) & 0xffu) << 8 | (in_wave(subgroup.es_threads()) & 0xffu);
}

uint32_t ngg_group_info(const NggSubgroup& subgroup) {
    return (subgroup.es_threads() & 0x1ffu) << 12 | (subgroup.gs_threads() & 0x1ffu) << 22;
}

NggLaneLaunch ngg_lane_launch(const NggSubgroup& subgroup, const NggSubgroupLimits& limits,
                              uint32_t wave, uint32_t lane) {
    NggLaneLaunch launch;
    const uint32_t t = wave * limits.wave_lanes + lane;
    if (t < subgroup.gs_threads()) {
        const uint32_t* slot = subgroup.prim_slot.data() + static_cast<size_t>(t) * 3u;
        if (limits.passthrough) {
            launch.v[0] = slot[0] | slot[1] << 10 | slot[2] << 20;
        } else {
            const uint32_t item = limits.esgs_item_size;
            launch.v[0] = slot[0] * item | (slot[1] * item) << 16;
            launch.v[1] = slot[2] * item;
        }
        launch.v[2] = subgroup.first_prim + t;
    }
    if (t < subgroup.es_threads()) {
        launch.v[5] = subgroup.first_vertex + subgroup.es_vertex[t];
        launch.v[8] = subgroup.instance;
    }
    return launch;
}

}  // namespace prosper::gpu
