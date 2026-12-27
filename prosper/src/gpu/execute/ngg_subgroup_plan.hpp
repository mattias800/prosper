// ngg_subgroup_plan.hpp -- partition a merged ES+GS NGG draw into guest subgroups, and the exact
// launch values each subgroup's waves receive (#3135, phase P1 of the merged-NGG lowering).
//
// Pure CPU, no Vulkan state, and nothing live calls it yet: it is the input to the production
// compute shell (P2), which runs ONE Vulkan workgroup per guest subgroup.
//
// The launch contract (SGPR s3, VGPRs v0..v8) is the one derived from the RDNA2 ISA and two
// independent compilers, checked against Kena's guest code, and recorded on #3135. What the public
// sources do not settle -- how the hardware partitions primitives into subgroups -- is encoded here
// as an explicit modelling POLICY, not as a claim about hardware:
//
//   * input primitives are packed in API order and never reordered;
//   * a subgroup closes when the next primitive would exceed ES_VERTS_PER_SUBGRP unique vertices,
//     GS_PRIMS_PER_SUBGRP (and GE_CNTL's group sizes), or prims x GS_MAX_VERT_OUT output vertices;
//   * ES vertices are deduplicated within a subgroup only;
//   * instances are never packed together (one instance per subgroup);
//   * a subgroup has max(es, gs, gs x GS_MAX_VERT_OUT) threads, so every output vertex a GS lane may
//     export has a lane (open question 2 on #3135);
//   * a limit is never exceeded. Mesa notes the hardware vertex grouper can overshoot
//     ES_VERTS_PER_SUBGRP by checking only after a whole primitive; never exceeding it is the
//     stricter, guest-safe choice (a guest sizes its LDS for the limit).
//
// Why a policy can be right without knowing the hardware's choice (hypothesis, CONFIDENCE: MED):
// NGG code reads its own counts from s3 rather than assuming full subgroups, so it is correct for
// any legal partition, and output order is input order whatever the partition. The admission step
// (P5) refuses the known ways a program can depend on the partition (side effects, GS instancing,
// order-sensitive strip states). Anything this planner cannot model returns a refusal, never a guess.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace prosper::gpu {

// The partition limits, decoded from the draw's registers.
struct NggSubgroupLimits {
    uint32_t es_verts_per_subgroup = 0;   // VGT_GS_ONCHIP_CNTL.ES_VERTS_PER_SUBGRP [10:0]
    uint32_t gs_prims_per_subgroup = 0;   // VGT_GS_ONCHIP_CNTL.GS_PRIMS_PER_SUBGRP [21:11]
    uint32_t prim_group_size = 0;   // GE_CNTL.PRIM_GRP_SIZE [8:0]
    // GE_CNTL.VERT_GRP_SIZE [17:9]. Taken as an ES-vertex limit (radv writes its NGG ES-vertex count
    // here; gfx11 renames the field VERTS_PER_SUBGRP). radv writes 256 to mean "vertex grouping off",
    // which the planner reads as no extra limit (exactly 256; other values are a limit); 0 (tessellation) leaves no usable limit and refuses.
    uint32_t vert_group_size = 0;
    uint32_t max_out_verts_per_subgroup = 0;   // GE_MAX_OUTPUT_PER_SUBGROUP [9:0]
    uint32_t gs_max_vert_out = 0;   // VGT_GS_MAX_VERT_OUT [10:0]
    uint32_t esgs_item_size = 0;   // VGT_ESGS_RING_ITEMSIZE [14:0], in dwords
    // NGG without a GS (VGT_SHADER_STAGES_EN: PRIMGEN_EN, no GS_EN): the VS is the primitive
    // shader. Each lane is at once ES vertex t and primitive t, and the vertices a subgroup exports
    // are its ES vertices, so GS_MAX_VERT_OUT plays no part: a subgroup has max(es, prims) threads,
    // GE_MAX_OUTPUT_PER_SUBGROUP bounds its ES vertices, and primitives are bounded by
    // GS_PRIMS_PER_SUBGRP and GE_CNTL.PRIM_GRP_SIZE alone (#3135 P7).
    bool vs_only = false;
    // The guest wave width (VGT_SHADER_STAGES_EN.GS_W32_EN selects 32): how many threads one wave
    // holds, so how many waves a subgroup needs and what s3 counts per wave.
    uint32_t wave_lanes = 64;
    // VGT_SHADER_STAGES_EN.PRIMGEN_PASSTHRU_EN: the hardware hands each primitive thread its
    // primitive already packed in v0, in the PRIM export format (subgroup-thread vertex indices at
    // [8:0], [18:10], [28:20]), and the program exports it as is. v1 carries nothing then. Mesa
    // (ac_nir_lower_ngg, "packed passthrough primitive") and LLPC (NggPrimShader's passthrough
    // path) both read v0 that way, and Yakuza Kiwami's Wave32 NGG VS programs export `prim v0`
    // without touching it. CONFIDENCE: MED (two compilers and the guest agree; the RDNA2 ISA does
    // not describe NGG launch VGPRs).
    bool passthrough = false;
    bool operator==(const NggSubgroupLimits&) const = default;
};

NggSubgroupLimits decode_ngg_subgroup_limits(uint32_t vgt_gs_onchip_cntl, uint32_t ge_cntl,
                                             uint32_t ge_max_output_per_subgroup,
                                             uint32_t vgt_gs_max_vert_out,
                                             uint32_t vgt_esgs_ring_itemsize);

// Input topologies the planner models. Anything else is refused.
// A point is a primitive of one vertex: its GS thread gets that vertex's offset in v0[15:0] and zeros for
// the offsets it has no vertices for.
enum class NggInputTopology : uint8_t { PointList, TriangleList, TriangleStrip };

// The draw. Input vertex k of an instance (k < vertex_count) is vertex k for a non-indexed draw and
// vertex indices[k] for an indexed one (#3135 P6). Either way VertexID (v5) = first_vertex + that
// vertex, and ES vertices are deduplicated by it within a subgroup -- so an indexed draw that
// repeats an index runs it on one ES lane, as the hardware's vertex grouper does.
struct NggDrawShape {
    NggInputTopology topology = NggInputTopology::TriangleList;
    uint32_t vertex_count = 0;   // an indexed draw: indices->size()
    uint32_t instance_count = 1;
    uint32_t first_vertex = 0;   // added to every VertexID (v5)
    // The guest's indices, widened to 32 bits, in API order (ngg_draw_indices.hpp). Null for a
    // non-indexed draw.
    std::shared_ptr<const std::vector<uint32_t>> indices;
};

struct NggSubgroupBudget {
    uint32_t max_subgroups = 1u << 16;
    // In Wave64 waves: 4 is 256 threads, the compute shell's workgroup bound. A Wave32 draw gets
    // the same thread budget (twice the waves). Wave counts above 15 are clamped: s3 carries the
    // wave count in four bits.
    uint32_t max_waves_per_subgroup = 4;
    bool operator==(const NggSubgroupBudget&) const = default;
};

// One guest subgroup: a run of consecutive input primitives of one instance.
struct NggSubgroup {
    uint32_t instance = 0;
    uint32_t first_vertex = 0;   // the draw's, carried so the launch has one source for VertexID
    uint32_t first_prim = 0;   // the instance-local index of the first primitive
    // Unique input vertices (VertexID before first_vertex: the index VALUE for an indexed draw), in
    // first-use order: ES lane e runs es_vertex[e].
    std::vector<uint32_t> es_vertex;
    // Per primitive, the ES lanes of its three vertices in input order; of a point, {lane, 0, 0}.
    std::vector<uint32_t> prim_slot;   // 3 per primitive
    uint32_t waves = 0;
    uint32_t es_threads() const { return static_cast<uint32_t>(es_vertex.size()); }
    uint32_t gs_threads() const { return static_cast<uint32_t>(prim_slot.size() / 3u); }
};

struct NggSubgroupPlan {
    std::vector<NggSubgroup> subgroups;
    std::string refusal;   // empty when the plan is complete
    bool ok() const { return refusal.empty(); }
};

// Every instance is partitioned identically (instances are never packed), so the plan is one
// instance's partition repeated with each InstanceID. Refusals: ngg-limits-unusable,
// ngg-subgroup-too-wide, ngg-subgroup-plan-budget, ngg-index-count-mismatch (an indexed shape whose
// vertex_count is not its index count).
NggSubgroupPlan plan_ngg_subgroups(const NggDrawShape& draw, const NggSubgroupLimits& limits,
                                   const NggSubgroupBudget& budget = {});

// The merged wave info SGPR (s3) for wave `wave` of `subgroup`, whose waves hold `wave_lanes` threads:
//   [31:28] waves in subgroup, [27:24] wave index, [23:16] GS wave id (0; programs reading it are
//   refused at admission), [15:8] GS threads in this wave, [7:0] ES threads in this wave.
uint32_t ngg_merged_wave_info(const NggSubgroup& subgroup, uint32_t wave, uint32_t wave_lanes = 64);

// The NGG group info SGPR (s2) every wave of `subgroup` receives: [20:12] the subgroup's ES vertex
// count, [30:22] its primitive (GS thread) count, every other bit 0. The fields Mesa and LLPC read
// (gs_tg_info / mergedGroupInfo); see ngg_subgroup_abi.hpp for the disagreement with the ISA table.
// The planner keeps both counts below 512 (ngg-limits-unusable otherwise).
uint32_t ngg_group_info(const NggSubgroup& subgroup);

// The launch VGPRs v0..v8 for lane `lane` of wave `wave`. Thread t = wave * limits.wave_lanes + lane.
//   GS threads (t < gs): v0 = slot0*ITEMSIZE | (slot1*ITEMSIZE) << 16, v1 = slot2*ITEMSIZE,
//     v2 = PrimitiveID (instance-local), v3 = 0 (GS instance; GS instancing is refused), v4 = 0.
//     Under limits.passthrough instead v0 = slot0 | slot1 << 10 | slot2 << 20 (edge flags and the
//     null bit clear) and v1 = 0.
//   ES threads (t < es): v5 = VertexID (first_vertex + index), v8 = InstanceID.
//   v6/v7 (ES user VGPRs) are not established and stay 0; admission refuses programs reading them.
//   Every other value is 0 (the hardware leaves it undefined; a correct program cannot depend on it).
// CONFIDENCE: HIGH on the layout (ISA + Mesa + LLPC agree, Kena's code reads it this way); MED on
// scaling the vertex offsets by ITEMSIZE (Mesa programs 1 and scales in the shader).
struct NggLaneLaunch {
    uint32_t v[9] = {};
};
NggLaneLaunch ngg_lane_launch(const NggSubgroup& subgroup, const NggSubgroupLimits& limits,
                              uint32_t wave, uint32_t lane);

}   // namespace prosper::gpu
