// ngg_subgroup_draw.hpp -- everything the Vulkan backend needs to run one merged ES+GS NGG draw
// (#3135 phase P4): the guest subgroups the planner made (P1), the compiled subgroup shell per wave
// count (P2), the pass-through raster stages that draw its export records (P3), and the launch
// records. Pure CPU and immutable once built, so a DrawItem and a BackendDraw can share it.
//
// HOW THE BACKEND RUNS IT. A draw carrying an NggSubgroupDraw is its own backend segment. In ONE
// command buffer, with no CPU wait, the backend records:
//   1. vkCmdFillBuffer zeroing every export block and the violation counters;
//   2. a barrier from that fill to the compute and vertex stages;
//   3. one dispatch per wave-count group, ascending W, one workgroup per subgroup of that W;
//   4. a barrier from COMPUTE_SHADER to the vertex (and geometry) stage;
//   5. the pass-through draws, one per RUN, in run order.
//
// WAVE-COUNT GROUPS AND RUNS. The shell is compiled for one W (its LocalSize is LW, L the guest wave
// width: 64, or 32 for a Wave32 program), and workgroup g of a dispatch reads launch record
// g * LW + i and writes export block g. So the
// subgroups of one W are dispatched together, in plan order, into their own export region. The
// planner can interleave wave counts (a strip's last subgroup per instance is often smaller), and
// guest primitive order is plan order, so the draw side visits blocks in PLAN order: a run is a
// maximal stretch of consecutive plan subgroups with one W, drawn by that W's pass-through stage
// with firstVertex = first_block * LW * K over that W's region.
//
// SET-0 RESOURCES. The shell reads its guest resources through set 0, at the bindings listed in
// `guest_bindings` (storage buffers and sampled textures; a shell declaring anything else is
// refused here). The draw carrying this description supplies them as its own set-0 resources.
#pragma once

#include "gpu/execute/ngg_subgroup_geometry.hpp"
#include "gpu/execute/ngg_subgroup_plan.hpp"
#include "gpu/recompiler/ngg_export_record.hpp"
#include "gpu/recompiler/ngg_raster_commit.hpp"
#include "gpu/recompiler/ngg_subgroup_shell.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace prosper::gpu {

// The stages compiled for one wave count W. Immutable and shared: a live producer caches them per
// program and register state (ngg_live_draw.hpp), so every draw of that shape reuses one copy.
struct NggSubgroupStages {
    uint32_t waves = 0;   // W, 1..4 (Wave64) or 1..8 (Wave32)
    std::shared_ptr<const std::vector<uint32_t>> shell;   // compute module, LocalSize LW
    std::shared_ptr<const std::vector<uint32_t>> raster_vertex;   // pass-through vertex stage
    std::vector<uint32_t> raster_geometry;   // the route's geometry stage, or empty
    // FNV-1a of `shell`, computed once here so the backend's pipeline cache never hashes the
    // module per draw.
    uint64_t shell_hash = 0;
    NggExportRecordLayout layout;   // what the shell writes
    // The set-0 storage-buffer bindings the shell ACCESSES (a declared binding no instruction reads
    // is left out, as the frontend's reflection leaves it unbuilt).
    std::vector<uint32_t> guest_bindings;
    uint32_t vertices_per_primitive = 3;   // K, as the vertex stage published it
};

// The subgroups of one wave count W.
struct NggSubgroupWaveGroup {
    uint32_t waves = 0;   // W, 1..4 (Wave64) or 1..8 (Wave32)
    uint32_t blocks = 0;   // subgroups of this W = workgroups dispatched = export blocks
    std::shared_ptr<const NggSubgroupStages> stages;
    std::shared_ptr<const NggLaunchWords> launch;   // shared with every draw of the same mesh
    uint32_t export_words = 0;   // blocks * layout.block_words(waves, L)
};

struct NggSubgroupDraw {
    uint32_t subgroups = 0;   // zero for a draw read back from a capture
    NggExportRecordLayout layout;
    NggOutputTopology topology = NggOutputTopology::TriangleList;
    NggLayerRoute route = NggLayerRoute::None;
    uint32_t vertices_per_primitive = 3;   // K
    bool count_violations = true;   // the vertex stage writes set 2 binding 2
    bool native_wave64 = false;   // every shell requires a native subgroup of wave_lanes lanes
    bool clip_distances = false;   // the vertex stage writes gl_ClipDistance
    uint32_t wave_lanes = 64;   // L: 64, or 32 for a Wave32 program (GS_W32_EN)
    uint32_t lds_bytes = 0;   // the shell's workgroup LDS (RSRC2_GS.LDS_SIZE), for device admission
    std::vector<NggSubgroupWaveGroup> groups;   // ascending W: the dispatch order
    std::vector<NggSubgroupRun> runs;   // plan order: the draw order
    std::vector<uint32_t> guest_bindings;   // set-0 bindings the shells read (kNggGuestTexture)
    std::vector<uint32_t> push_constants;   // s8.. (then s0:s1 when the address is known)
};

struct NggSubgroupDrawRequest {
    const uint32_t* linked_code = nullptr;   // the linked ES+GS program
    size_t dwords = 0;
    const ShaderResourceTable* resources = nullptr;
    // `waves` is ignored: each group sets its own. `wave_lanes` is taken from `limits` (the plan, the
    // shell and the raster stage share one width).
    NggSubgroupShellConfig shell;
    NggSubgroupLimits limits;
    NggDrawShape shape;
    NggSubgroupBudget budget;
    std::shared_ptr<const NggSubgroupGeometry> geometry;   // built from the three above when unset
    // `layout`, `waves` and `wave_lanes` are ignored: the builder fills them per group.
    NggRasterCommitConfig raster;
    // The interpolation geometry stage the draw's pixel stage needs, built against the vertex
    // stage's published interface (its layer location). Required for the InterpolationGeometry
    // route; also used with route None (no layer read). Ignored by the other routes, which the
    // route selection only picks when no interpolation stage is required.
    std::function<std::vector<uint32_t>(const NggRasterCommitInterface&)> interpolation_geometry;
    std::vector<uint32_t> push_constants;
    RecompileDiagnosticContext diagnostic{RecompileDiagnosticStage::Vertex, 0};
};

// Plans, compiles and lays out the draw. Returns null with `refusal` set ("reason=<name> ...") on
// any refusal of its parts, or: ngg-draw-plan (the planner refused; its reason follows),
// ngg-draw-empty (no subgroups), ngg-draw-layout-varies (the shells' record layouts differ by W),
// ngg-draw-guest-resource-unsupported (a shell declares a storage image, a uniform block,
// an array of textures or of unknown length, or a set other than 0 and 2), ngg-draw-geometry-unavailable (the route needs a geometry stage that
// could not be built), ngg-draw-push-constants (the words disagree with the shell configuration),
// ngg-interpolation-geometry-needs-triangles (an interpolation stage for a line list).
std::shared_ptr<const NggSubgroupDraw>
build_ngg_subgroup_draw(const NggSubgroupDrawRequest& request, std::string* refusal = nullptr);

// The two halves of build_ngg_subgroup_draw, for a producer that caches the compiled half.
//
// compile_ngg_subgroup_stages compiles the shell and the raster stages for one wave count. It reads
// the request's program, resources, shell, raster and interpolation fields only -- never the draw
// shape, the budget or the push constant VALUES -- so its result can be shared by every draw whose
// compile inputs are equal.
std::shared_ptr<const NggSubgroupStages>
compile_ngg_subgroup_stages(const NggSubgroupDrawRequest& request, uint32_t waves,
                            std::string* refusal = nullptr);

// Plans the draw and lays it out over the stages `stages_for(W)` supplies for each wave count the
// plan uses (null with its refusal set when that W cannot be compiled).
using NggSubgroupStagesSource =
    std::function<std::shared_ptr<const NggSubgroupStages>(uint32_t waves, std::string* refusal)>;
std::shared_ptr<const NggSubgroupDraw>
assemble_ngg_subgroup_draw(const NggSubgroupDrawRequest& request,
                           const NggSubgroupStagesSource& stages_for,
                           std::string* refusal = nullptr);

// FNV-1a over 32-bit words (the shell pipeline key).
uint64_t ngg_words_hash(const std::vector<uint32_t>& words);

// A guest binding: its number, the storage buffers behind it less one (more than one for a table of
// buffers or for guest memory itself), and whether it is a sampled texture (an image and its sampler).
inline constexpr uint32_t kNggGuestTexture = 1u << 31;
inline constexpr uint32_t kNggGuestCountShift = 16, kNggGuestMostBuffers = 1u << 15;
constexpr uint32_t ngg_guest_binding_number(uint32_t guest) {
    return guest & ((1u << kNggGuestCountShift) - 1u);
}
constexpr uint32_t ngg_guest_binding_count(uint32_t guest) {
    return ((guest & ~kNggGuestTexture) >> kNggGuestCountShift) + 1u;
}

// The set-0 bindings a shell module declares, ascending within each kind, or false when it declares
// anything the backend cannot bind as one of those two (see ngg-draw-guest-resource-unsupported).
bool ngg_shell_guest_bindings(const std::vector<uint32_t>& spirv, std::vector<uint32_t>* bindings);

}   // namespace prosper::gpu
