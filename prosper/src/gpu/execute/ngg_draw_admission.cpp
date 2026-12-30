// ngg_draw_admission.cpp -- see ngg_draw_admission.hpp.
#include "gpu/execute/ngg_draw_admission.hpp"

#include "gpu/pm4/vgt_shader_stages.hpp"
#include "gpu/recompiler/ngg_raster_commit.hpp"

#include <cstdint>
#include <mutex>
#include <string>

namespace prosper::gpu {

namespace {

std::mutex& host_mutex() {
    static std::mutex mutex;
    return mutex;
}
NggHostCapabilities& host_slot() {
    static NggHostCapabilities capabilities;
    return capabilities;
}

constexpr uint32_t kPrimPointList = 1;
constexpr uint32_t kPrimTriangleList = 4;
constexpr uint32_t kPrimTriangleStrip = 6;
// Both encodings the ordinary draw path synthesizes a rectangle for (needs_rect_list_synthesis).
constexpr uint32_t kPrimRectListLegacy = 7;
constexpr uint32_t kPrimRectList = 17;

}   // namespace

void publish_ngg_host_capabilities(const NggHostCapabilities& capabilities) {
    const std::lock_guard lock(host_mutex());
    host_slot() = capabilities;
    host_slot().published = true;
}

NggHostCapabilities published_ngg_host_capabilities() {
    const std::lock_guard lock(host_mutex());
    return host_slot();
}

const char* ngg_barycentric_refusal(const NggDrawRegisters& registers) {
    const VgtShaderStages stages{registers.vgt_shader_stages_en};
    if (!stages.primgen_enabled()) return nullptr;
    if (registers.primitive_type == kPrimTriangleStrip) return "ngg-strip-order-visible";
    // What a GS makes of points is rasterized in the order it emits, as with a list of triangles.
    const bool gs_points = stages.gs_enabled() && registers.primitive_type == kPrimPointList;
    if (registers.primitive_type != kPrimTriangleList && !gs_points)
        return "ngg-barycentric-primitive";
    if ((registers.pa_su_sc_mode_cntl >> 19) & 1u) return "ngg-barycentric-provoking-last";
    if (stages.gs_enabled() &&
        ngg_output_topology(registers.vgt_gs_out_prim_type) != NggOutputTopology::TriangleList)
        return "ngg-barycentric-line-output";
    return nullptr;
}

NggDrawAdmission admit_ngg_draw(const NggDrawRegisters& registers, const NggDrawFacts& facts,
                                const NggHostCapabilities& host) {
    NggDrawAdmission admission;
    const VgtShaderStages stages{registers.vgt_shader_stages_en};
    if (!stages.primgen_enabled()) return admission;
    // #3135 P7: NGG without a GS runs the VS as the primitive shader. Its launch is the merged
    // one (s3 counts, v0/v1 vertex offsets scaled by ESGS_RING_ITEMSIZE, v5 VertexID, v8
    // InstanceID): Kena's culling VS programs read exactly those, and the ABI analysis admits them
    // unchanged. Only the partition differs (NggSubgroupLimits::vs_only). CONFIDENCE: MED -- the
    // layout rests on the merged path's evidence (Kena's merged LUT producer, checked against its
    // guest code) and on what these programs read; no VS-only draw has rendered on hardware-
    // checked output yet.
    admission.vs_only = !stages.gs_enabled();
    admission.applies = true;
    const auto refuse = [&](const char* reason) {
        admission.refusal = reason;
        return admission;
    };
    if (!host.published) return refuse("ngg-host-unpublished");
    if (registers.missing) return refuse("ngg-register-missing");
    // GS_W32_EN: the program runs in Wave32 waves. The shell, the planner and the raster commit all
    // take the width (NggSubgroupLimits::wave_lanes), so it is no longer refused (#4808: Yakuza
    // Kiwami's NGG VS programs). A passthrough launch is modelled without a GS only.
    if (stages.primgen_passthrough() && !admission.vs_only) return refuse("ngg-passthrough-gs");
    if (ngg_gs_instance_count(registers.vgt_gs_instance_cnt) > 1u)
        return refuse("ngg-gs-instancing");
    if (registers.primitive_type == kPrimTriangleList)
        admission.shape.topology = NggInputTopology::TriangleList;
    else if (registers.primitive_type == kPrimTriangleStrip)
        admission.shape.topology = NggInputTopology::TriangleStrip;
    else if (registers.primitive_type == kPrimPointList && !admission.vs_only)
        // CONFIDENCE: HIGH -- Astro Bot's particles: its GS masks v0 with 0xfffc and reads the one
        // vertex there. Without a GS the points themselves would be rasterized, which nothing here
        // does.
        admission.shape.topology = NggInputTopology::PointList;
    else if (admission.vs_only && (registers.primitive_type == kPrimRectListLegacy ||
                                   registers.primitive_type == kPrimRectList)) {
        // A rectangle is three vertices, so it is partitioned and launched like a list triangle and
        // the primitive shader exports it as one primitive of three vertices. Only the rasterizer
        // adds the fourth corner: here the rect geometry stage does, as on the ordinary draw path.
        // CONFIDENCE: MED (#4808: Yakuza Kiwami's full-screen passes; no register reference states
        // the VS-only rule).
        admission.shape.topology = NggInputTopology::TriangleList;
        admission.rect_list = true;
    } else
        return refuse("ngg-input-topology");
    // Without a GS there is no GS output primitive type to read: the primitive shader exports the
    // INPUT primitives it keeps (culling drops some, never changes their kind), so a triangle list
    // or strip comes out as triangles. VGT_GS_OUT_PRIM_TYPE is not consulted for it. Kena's culling
    // VS programs run with that register at 0 -- POINTLIST if it applied -- while the title draws
    // their geometry as triangles on PS5. CONFIDENCE: MED (Kena's register values and its PS5
    // picture; no published register reference states the VS-only rule). Inputs other than a
    // triangle list, strip or rectangle were refused above (ngg-input-topology), by name.
    admission.topology = admission.vs_only ? NggOutputTopology::TriangleList
                                           : ngg_output_topology(registers.vgt_gs_out_prim_type);
    if (admission.topology == NggOutputTopology::Unsupported) return refuse("ngg-output-topology");
    if (facts.indexed) {
        if (facts.index_refusal) return refuse(facts.index_refusal);
        if (!facts.indices) return refuse("ngg-index-unavailable");
    }
    if (facts.indirect) return refuse("ngg-indirect");

    const uint32_t vs_out = registers.pa_cl_vs_out_cntl;
    if (vs_out & kVsOutUseVtxViewportIndx) return refuse("ngg-viewport-index");
    if (vs_out & kVsOutUseVtxPointSize) return refuse("ngg-point-size");
    // The enabled vectors follow POS0 without gaps: misc, distances 0..3, distances 4..7.
    // CONFIDENCE: HIGH on the packing (Mesa's si_llvm_build_vs_exports and radv's export_vs number
    // them so), and two titles agree: Resident Evil Requiem and Onimusha write the
    // layer to POS1.z and four distances to POS2, Nikoderiko's 0x00400001 writes one to POS1.x.
    NggVertexDistances& distances = admission.distances;
    distances.clip = static_cast<uint8_t>(vs_out & kVsOutClipDistanceMask);
    distances.cull = static_cast<uint8_t>((vs_out & kVsOutCullDistanceMask) >> 8u);
    uint8_t next = (vs_out & kVsOutMiscVecEna) ? 2u : 1u;
    if (vs_out & kVsOutCcDist0VecEna) distances.vector[0] = next++;
    if (vs_out & kVsOutCcDist1VecEna) distances.vector[1] = next++;
    const uint32_t used = distances.clip | distances.cull;
    if (((used & 0x0fu) && !distances.vector[0]) || ((used & 0xf0u) && !distances.vector[1]) ||
        (used && (vs_out & kVsOutUseVtxRenderTargetIndx) && !(vs_out & kVsOutMiscVecEna)))
        return refuse("ngg-distance-vector-missing");
    if (distances.clip) {
        if (registers.pa_cl_clip_cntl & (1u << 16))
            return refuse("ngg-clip-distance-clip-disabled");
        if (facts.interpolation_geometry_required || admission.rect_list)
            return refuse("ngg-clip-distance-geometry");
        if (!host.clip_distance) return refuse("ngg-host-clip-distance");
    }
    // The edge flag is POS1.y; a program that does not write it is unaffected (the raster stage).
    admission.edge_flag_from_pos1 = (vs_out & kVsOutUseVtxEdgeFlag) && (vs_out & kVsOutMiscVecEna);
    if (registers.pa_cl_clip_cntl & 0x3fu) return refuse("ngg-user-clip-plane");   // UCP_ENA [5:0]
    if (vs_out & kVsOutUseVtxKillFlag) return refuse("ngg-vertex-kill-flag");
    if (vs_out & kVsOutUndecodedMask) return refuse("ngg-vs-out-undecoded");
    admission.layer_from_pos1 = (vs_out & kVsOutUseVtxRenderTargetIndx) != 0;
    if (admission.layer_from_pos1) {
        if (facts.depth_only) {
            // No colour slot is written: the layer addresses the depth attachment. A depth array
            // is replayed once per slice (the backend keeps one single-layer image per guest
            // slice, keyed by SLICE_START). The layer is taken relative to SLICE_START, as an
            // array view's index is. CONFIDENCE: MED (Kena's cube shadow passes program
            // SLICE_START 0, so the two readings agree on every observed draw).
            if (!facts.depth_bound) return refuse("ngg-layer-target-not-layered");
            if (!facts.depth_view_known || !facts.depth_slice_count)
                return refuse("ngg-layer-target-not-single-slice");
            admission.layer_slices = facts.depth_slice_count;
            if (facts.depth_slice_count > 1u) {
                admission.depth_slice_fanout = facts.depth_slice_count;
                admission.depth_first_slice = facts.depth_first_slice;
            }
        } else if (facts.target_slices) {
            if (facts.target_first_slice) return refuse("ngg-layer-slice-start");
            // A layered colour pass binds its depth/stencil as one single-layer image, so a layer
            // above 0 would test and write depth nowhere the guest's surface has it.
            if (facts.depth_attached) return refuse("ngg-layer-attachments-mixed");
            admission.layer_slices = facts.target_slices;
        } else if (facts.target_single_slice) {
            if (facts.depth_bound && facts.depth_view_known && facts.depth_slice_count > 1u)
                return refuse("ngg-layer-attachments-mixed");
            // Every bound attachment must be one slice, not colour target 0 alone: otherwise the
            // layer may address a real slice the raster commit would cull (#3135 P7 review).
            if (!facts.other_attachments_single_slice)
                return refuse("ngg-layer-target-not-single-slice");
            // A one-slice view: layer 0 is its only slice. A primitive naming another layer is
            // culled and counted by the raster commit, the rule a volume's out-of-range layers
            // already follow (CONFIDENCE: LOW on cull versus clamp, ngg_raster_commit.hpp) -- here
            // it is visible as a counted cull rather than a draw silently placed at slice 0.
            // Kena's culling VS programs export POS1.z into 2D scene targets (#3135 P7).
            admission.layer_slices = 1;
        } else {
            return refuse("ngg-layer-target-not-layered");
        }
    }
    // The raster stage rotates the provoking vertex to the front; the rect stage takes a constant
    // attribute from there and finds the shared corner by distance, whatever the rotation.
    admission.provoking_vertex_last = (registers.pa_su_sc_mode_cntl >> 19) & 1u;
    // The rect stage writes no gl_Layer.
    if (admission.rect_list && admission.layer_from_pos1 && admission.layer_slices > 1u &&
        !admission.depth_slice_fanout)
        return refuse("ngg-rect-list-layered");
    if (admission.shape.topology == NggInputTopology::TriangleStrip) {
        const bool culls = (registers.pa_su_sc_mode_cntl & 3u) != 0;   // CULL_FRONT, CULL_BACK
        if (culls || (registers.spi_ps_input_ena & kPsInputFrontFace) || facts.flat_input_mask ||
            facts.raw_vertex_input_mask)
            return refuse("ngg-strip-order-visible");
    }
    if (facts.barycentrics_bound)
        if (const char* rule = ngg_barycentric_refusal(registers)) return refuse(rule);

    // The range is absolute, so its start says only which words the program does not read.
    if (!facts.user_data_range_known || facts.user_data_range_end > kNggShellMaxPushWords)
        return refuse("ngg-user-data-range");
    // Whether two more push words are needed for s0:s1 depends on the program, so the live producer
    // checks that room (ngg_live_draw.cpp).
    admission.user_sgprs =
        gs_loaded_user_sgprs(registers.spi_shader_pgm_rsrc2_gs, facts.user_data_range_end);
    if (admission.user_sgprs > kNggShellMaxPushWords) return refuse("ngg-user-sgpr-count");

    admission.lds_granules = ngg_rsrc2_gs_lds_size(registers.spi_shader_pgm_rsrc2_gs);
    const uint64_t lds_bytes = uint64_t{admission.lds_granules} * kNggLdsGranuleDwords * 4u;
    if (admission.lds_granules > kNggMaxLdsGranules || lds_bytes > host.max_compute_shared_memory)
        return refuse("ngg-lds-limit");
    if (!host.compute) return refuse("ngg-host-compute");

    admission.limits = decode_ngg_subgroup_limits(
        registers.vgt_gs_onchip_cntl, registers.ge_cntl, registers.ge_max_output_per_subgroup,
        registers.vgt_gs_max_vert_out, registers.vgt_esgs_ring_itemsize);
    admission.limits.vs_only = admission.vs_only;
    admission.limits.wave_lanes = stages.gs_wave32() ? 32u : 64u;
    admission.limits.passthrough = stages.primgen_passthrough();
    admission.shape.vertex_count = facts.vertex_count;
    if (facts.indexed) {
        admission.shape.indices = facts.indices;
        admission.shape.vertex_count = static_cast<uint32_t>(facts.indices->size());
    }
    admission.shape.instance_count = facts.instance_count;
    // CONFIDENCE: HIGH -- it is added to the vertex number as in every other draw. A negative one is
    // for indexed draws and wraps back into range.
    admission.shape.first_vertex = static_cast<uint32_t>(facts.vertex_offset);

    NggLayerRouteQuery query;
    query.topology = admission.topology;
    // A one-slice target is addressed without a layer route (ngg_raster_commit: cull only), and a
    // depth array by per-slice replay, also without one.
    query.layer_from_pos1 =
        admission.layer_from_pos1 && admission.layer_slices > 1u && !admission.depth_slice_fanout;
    const bool geometry_stage = facts.interpolation_geometry_required || admission.rect_list;
    query.interpolation_geometry_required = geometry_stage;
    query.shader_output_layer = host.shader_output_layer;
    query.geometry_shader = host.geometry_shader;
    std::string why;
    admission.route = select_ngg_layer_route(query, &why);
    if (why.find("ngg-interpolation-geometry-needs-triangles") != std::string::npos)
        return refuse("ngg-interpolation-geometry-needs-triangles");
    if (!why.empty()) return refuse("ngg-layer-route-unavailable");
    if (geometry_stage && !host.geometry_shader) return refuse("ngg-layer-route-unavailable");
    admission.count_violations = host.vertex_pipeline_stores;
    admission.native_wave64 = stages.gs_wave32() ? host.native_wave32 : host.native_wave64;
    return admission;
}

const char* ngg_device_refusal(const NggSubgroupDraw& draw, const NggHostCapabilities& host) {
    if (!host.compute) return "ngg-backend-no-compute";
    if (draw.groups.empty() || draw.runs.empty() ||
        draw.push_constants.size() * 4u > host.max_push_constants_size)
        return "ngg-backend-description";
    for (const NggSubgroupWaveGroup& group : draw.groups)
        if (!group.stages || !group.stages->shell || !group.stages->raster_vertex || !group.launch)
            return "ngg-backend-description";
    if (draw.count_violations && !host.vertex_pipeline_stores)
        return "ngg-backend-vertex-stores-unavailable";
    const bool geometry_route = draw.route == NggLayerRoute::ForwardingGeometry ||
                                draw.route == NggLayerRoute::InterpolationGeometry;
    bool any_geometry = geometry_route;
    for (const NggSubgroupWaveGroup& group : draw.groups)
        any_geometry |= !group.stages->raster_geometry.empty();
    if ((draw.route == NggLayerRoute::ShaderOutputLayer && !host.shader_output_layer) ||
        (any_geometry && !host.geometry_shader))
        return "ngg-backend-layer-route-unavailable";
    if (draw.clip_distances && !host.clip_distance) return "ngg-backend-clip-distance-unavailable";
    if (draw.native_wave64 && !(draw.wave_lanes == 32u ? host.native_wave32 : host.native_wave64))
        return "ngg-backend-wave64-unavailable";
    if (draw.lds_bytes > host.max_compute_shared_memory) return "ngg-backend-lds-limit";
    for (const NggSubgroupWaveGroup& group : draw.groups) {
        const uint32_t local = draw.wave_lanes * group.waves;
        if (local > host.max_compute_workgroup_size_x ||
            local > host.max_compute_workgroup_invocations ||
            group.blocks > host.max_compute_workgroup_count_x ||
            (draw.native_wave64 && group.waves > host.max_compute_workgroup_subgroups))
            return "ngg-backend-workgroup-limit";
        const uint64_t launch_bytes = uint64_t{group.launch->words.size()} * 4u;
        const uint64_t export_bytes = uint64_t{group.export_words} * 4u;
        if (launch_bytes > host.max_storage_buffer_range ||
            export_bytes > host.max_storage_buffer_range)
            return "ngg-backend-buffer-range";
    }
    return nullptr;
}

}   // namespace prosper::gpu
