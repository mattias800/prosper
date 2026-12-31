#include "gpu/execute/refused_graphics_compile.hpp"
// ngg_subgroup_draw.cpp -- see ngg_subgroup_draw.hpp.
#include "gpu/execute/ngg_subgroup_draw.hpp"

#include "gpu/diagnostics/refused_shader_dump.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace prosper::gpu {

namespace {

std::shared_ptr<const NggSubgroupDraw> fail(std::string* refusal, std::string reason) {
    if (refusal) *refusal = "reason=" + std::move(reason);
    return nullptr;
}

bool same_layout(const NggExportRecordLayout& a, const NggExportRecordLayout& b) {
    return a.words_per_lane == b.words_per_lane && a.pos1_word == b.pos1_word &&
           a.first_param_word == b.first_param_word && a.param_targets == b.param_targets &&
           a.prim_channels == b.prim_channels && a.pos0_channels == b.pos0_channels &&
           a.pos1_channels == b.pos1_channels && a.param_channels == b.param_channels &&
           a.pos23_word == b.pos23_word && a.pos23_channels == b.pos23_channels;
}

}   // namespace

bool ngg_shell_guest_bindings(const std::vector<uint32_t>& spirv, std::vector<uint32_t>* bindings) {
    // SPIR-V opcodes, decorations and storage classes read below.
    constexpr uint32_t kOpTypeImage = 25, kOpTypeSampledImage = 27;
    constexpr uint32_t kOpTypeArray = 28, kOpTypeRuntimeArray = 29, kOpTypePointer = 32;
    constexpr uint32_t kOpConstant = 43;
    constexpr uint32_t kOpVariable = 59, kOpDecorate = 71;
    constexpr uint32_t kDecBinding = 33, kDecSet = 34;
    constexpr uint32_t kUniformConstant = 0, kStorageBuffer = 12;
    std::map<uint32_t, uint32_t> set_of, binding_of, pointee_of, variable_type, variable_class;
    std::map<uint32_t, uint32_t> constants, array_length;   // 0: not known
    std::set<uint32_t> textures;
    if (spirv.size() < 5) return false;
    for (size_t word = 5; word < spirv.size();) {
        const uint32_t count = spirv[word] >> 16, opcode = spirv[word] & 0xffffu;
        if (!count || word + count > spirv.size()) return false;
        // A storage image (Sampled 2) is written by the shell, which nothing here orders.
        if (opcode == kOpTypeImage && (count < 8 || spirv[word + 7] != 1u)) return false;
        if (opcode == kOpTypeSampledImage && count >= 3) textures.insert(spirv[word + 1]);
        if (opcode == kOpDecorate && count >= 4) {
            if (spirv[word + 2] == kDecSet) set_of[spirv[word + 1]] = spirv[word + 3];
            if (spirv[word + 2] == kDecBinding) binding_of[spirv[word + 1]] = spirv[word + 3];
        }
        if (opcode == kOpConstant && count == 4) constants[spirv[word + 2]] = spirv[word + 3];
        if (opcode == kOpTypeRuntimeArray && count >= 3) array_length[spirv[word + 1]] = 0;
        if (opcode == kOpTypeArray && count >= 4) {
            const auto length = constants.find(spirv[word + 3]);
            array_length[spirv[word + 1]] = length == constants.end() ? 0u : length->second;
        }
        if (opcode == kOpTypePointer && count >= 4) pointee_of[spirv[word + 1]] = spirv[word + 3];
        if (opcode == kOpVariable && count >= 4) {
            variable_type[spirv[word + 2]] = spirv[word + 1];
            variable_class[spirv[word + 2]] = spirv[word + 3];
        }
        word += count;
    }
    std::vector<uint32_t> out;
    for (const auto& [id, set] : set_of) {
        const auto binding = binding_of.find(id);
        const auto storage = variable_class.find(id);
        if (binding == binding_of.end() || storage == variable_class.end()) return false;
        // Storage buffers: a StorageBuffer-class variable, or a descriptor array of known length.
        // A texture: a UniformConstant variable holding an image and its sampler. Neither is a
        // uniform block, a separate image or a separate sampler.
        const auto pointee = pointee_of.find(variable_type[id]);
        if (pointee == pointee_of.end()) return false;
        const auto array = array_length.find(pointee->second);
        const uint32_t buffers = array == array_length.end() ? 1u : array->second;
        if (!buffers || buffers > kNggGuestMostBuffers ||
            binding->second >= 1u << kNggGuestCountShift)
            return false;
        const bool texture =
            storage->second == kUniformConstant && textures.contains(pointee->second);
        if (!texture && storage->second != kStorageBuffer) return false;
        if (set == kNggShellDescriptorSet) continue;   // the shell's own I/O
        if (set != 0) return false;
        out.push_back(binding->second | (buffers - 1u) << kNggGuestCountShift |
                      (texture ? kNggGuestTexture : 0u));
    }
    std::sort(out.begin(), out.end());
    std::set<uint32_t> numbers;
    for (const uint32_t guest : out)
        if (!numbers.insert(ngg_guest_binding_number(guest)).second) return false;
    if (bindings) *bindings = std::move(out);
    return true;
}

uint64_t ngg_words_hash(const std::vector<uint32_t>& words) {
    uint64_t hash = 1469598103934665603ull;
    for (uint32_t word : words) hash = (hash ^ word) * 1099511628211ull;
    return hash;
}

std::shared_ptr<const NggSubgroupStages>
compile_ngg_subgroup_stages(const NggSubgroupDrawRequest& request, uint32_t waves,
                            std::string* refusal) {
    const auto refuse = [&](std::string reason) -> std::shared_ptr<const NggSubgroupStages> {
        if (refusal) *refusal = std::move(reason);
        return nullptr;
    };
    auto stages = std::make_shared<NggSubgroupStages>();
    stages->waves = waves;
    NggSubgroupShellConfig shell = request.shell;
    shell.waves = waves;
    shell.wave_lanes = request.limits.wave_lanes;   // one width for the plan, shell and raster
    std::string why;
    struct Context {
        const NggSubgroupDrawRequest* request;
        const NggSubgroupShellConfig* shell;
        NggExportRecordLayout* layout;
        std::string* why;
    } context{&request, &shell, &stages->layout, &why};
    auto module = observe_ngg_shader_attempt(
        request, shell,
        [p = &context] {
            return recompile_ngg_subgroup(p->request->linked_code, p->request->dwords,
                                          p->request->resources, *p->shell, p->layout,
                                          p->request->diagnostic, p->why);
        },
        &why);
    if (module.empty()) return refuse(why);
    std::vector<uint32_t> declared;
    if (!ngg_shell_guest_bindings(module, &declared))
        return refuse("reason=ngg-draw-guest-resource-unsupported");
    // Only the bindings the shell ACCESSES: the same reflection the frontend materializes set 0
    // from, which leaves a declared-but-unread binding (a direct V# every load bypasses) unbuilt.
    const DescriptorValidationReport used =
        validate_spirv_descriptor_interface(module, nullptr, 0, SpirvShaderStage::Compute, false);
    for (uint32_t binding : declared)
        if (std::any_of(used.descriptors.begin(), used.descriptors.end(), [&](const auto& d) {
                return d.set == 0 && d.binding == ngg_guest_binding_number(binding);
            }))
            stages->guest_bindings.push_back(binding);
    stages->shell_hash = ngg_words_hash(module);
    stages->shell = std::make_shared<const std::vector<uint32_t>>(std::move(module));
    NggRasterCommitConfig raster = request.raster;
    raster.layout = stages->layout;
    raster.waves = waves;
    raster.wave_lanes = request.limits.wave_lanes;
    NggRasterCommitInterface published;
    auto vertex = build_ngg_raster_commit_vertex(raster, &published, &why);
    if (vertex.empty()) return refuse(why);
    if (raster.distances.clip && request.interpolation_geometry)
        return refuse("reason=ngg-clip-distance-geometry");
    stages->raster_vertex = std::make_shared<const std::vector<uint32_t>>(std::move(vertex));
    stages->vertices_per_primitive = published.vertices_per_primitive;
    if (raster.route == NggLayerRoute::ForwardingGeometry)
        stages->raster_geometry =
            build_ngg_layer_forward_geometry(published, raster.float_transport);
    // The interpolation stage is built whenever the request supplies it: for its own layer route,
    // and for a draw that needs it although no layer is read (route None).
    if ((raster.route == NggLayerRoute::InterpolationGeometry ||
         raster.route == NggLayerRoute::None) &&
        request.interpolation_geometry)
        stages->raster_geometry = request.interpolation_geometry(published);
    if ((raster.route == NggLayerRoute::ForwardingGeometry ||
         raster.route == NggLayerRoute::InterpolationGeometry ||
         (raster.route == NggLayerRoute::None && request.interpolation_geometry)) &&
        stages->raster_geometry.empty())
        return refuse("reason=ngg-draw-geometry-unavailable");
    // The ordinary vertex attempt runs first and refuses what only this route can express.
    note_refused_shader_recovered("vs", request.diagnostic.program_address, request.linked_code,
                                  request.dwords, "merged-NGG");
    note_refused_shader_recovered("vsngg", request.diagnostic.program_address, request.linked_code,
                                  request.dwords, "merged-NGG");
    return stages;
}

std::shared_ptr<const NggSubgroupDraw>
assemble_ngg_subgroup_draw(const NggSubgroupDrawRequest& request,
                           const NggSubgroupStagesSource& stages_for, std::string* refusal) {
    auto draw = std::make_shared<NggSubgroupDraw>();
    const auto geometry = request.geometry
                              ? request.geometry
                              : build_ngg_geometry(request.shape, request.limits, request.budget);
    if (!geometry->refusal.empty()) return fail(refusal, geometry->refusal);
    draw->subgroups = geometry->subgroups;
    draw->runs = geometry->runs;
    const uint32_t push_words =
        request.shell.user_sgprs + (request.shell.user_data_address_known ? 2u : 0u);
    if (request.push_constants.size() != push_words)
        return fail(refusal, "ngg-draw-push-constants");
    draw->push_constants = request.push_constants;
    draw->topology = request.raster.topology;
    draw->route = request.raster.route;
    draw->count_violations = request.raster.count_violations;
    draw->clip_distances = request.raster.distances.clip != 0;
    draw->native_wave64 = request.shell.native_wave64;
    draw->wave_lanes = request.limits.wave_lanes;
    draw->lds_bytes = request.shell.rsrc2_gs_lds_size * kNggLdsGranuleDwords * 4u;
    // The interpolation stage's input is Triangles (select_ngg_layer_route refuses the same case).
    const bool interpolation =
        request.raster.route == NggLayerRoute::InterpolationGeometry ||
        (request.raster.route == NggLayerRoute::None && request.interpolation_geometry);
    if (interpolation && request.raster.topology != NggOutputTopology::TriangleList)
        return fail(refusal, "ngg-interpolation-geometry-needs-triangles");

    draw->groups.reserve(geometry->groups.size());
    for (const NggSubgroupGeometry::Group& vertices : geometry->groups) {
        const uint32_t waves = vertices.waves;
        NggSubgroupWaveGroup group;
        group.waves = waves;
        group.blocks = vertices.blocks;
        group.launch = vertices.launch;
        std::string why;
        group.stages = stages_for(waves, &why);
        if (!group.stages || group.stages->waves != waves) {
            if (refusal) *refusal = why.empty() ? "reason=ngg-draw-stages-unavailable" : why;
            return nullptr;
        }
        if (draw->groups.empty()) {
            draw->layout = group.stages->layout;
            draw->guest_bindings = group.stages->guest_bindings;
            draw->vertices_per_primitive = group.stages->vertices_per_primitive;
        } else {
            if (!same_layout(group.stages->layout, draw->layout))
                return fail(refusal, "ngg-draw-layout-varies");
            if (group.stages->guest_bindings != draw->guest_bindings)
                return fail(refusal, "ngg-draw-guest-resource-unsupported");
        }
        draw->groups.push_back(std::move(group));
    }

    for (NggSubgroupWaveGroup& group : draw->groups)
        group.export_words = group.blocks * draw->layout.block_words(group.waves, draw->wave_lanes);
    return draw;
}

std::shared_ptr<const NggSubgroupDraw>
build_ngg_subgroup_draw(const NggSubgroupDrawRequest& request, std::string* refusal) {
    return assemble_ngg_subgroup_draw(
        request,
        [&](uint32_t waves, std::string* why) {
            return compile_ngg_subgroup_stages(request, waves, why);
        },
        refusal);
}

}   // namespace prosper::gpu
