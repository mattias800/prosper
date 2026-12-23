// test_ngg_volume_slice_gs -- a merged ES+GS NGG draw that writes one volume slice per instance,
// with the shape of Unreal 5's write-to-slice program (#3135): the ES half stores a 28-byte record
// per vertex in LDS and leaves with `s_swappc_b64 null, s[6:7]`; the GS half re-emits each triangle
// to a second LDS area across a barrier, asks for its output with GS_ALLOC_REQ and exports the
// record's instance as the layer in POS1.z.
//
// The two halves are joined by the production link (rdna2_vertex_prolog_info + ngg_linked_chain), so
// an unlinked front half fails here and not only in a title. Both are project-written; assembled with
// llvm-mc -mcpu=gfx1030.
#include "fixtures/render_runner.h"

#include "fixtures/ngg_raster_runner.h"
#include "gpu/execute/ngg_live_draw.hpp"
#include "gpu/execute/ngg_subgroup_draw.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test;

namespace {

constexpr uint32_t kSize = 16;
constexpr float kClear[4] = {-1.0f, -1.0f, -1.0f, -1.0f};

// EXEC = the wave's ES lanes (s_bfe_u64 exec, -1, s3 << 16). Thread t = wave * 64 + lane writes, at
// byte 28 * t: u, v, x, y, 0, 1 from VertexID (u = bit 0, v = bit 1, x = 2u - 1, y = 1 - 2v), then
// InstanceID (v8). The last instruction is s_swappc_b64 null, s[6:7].
const uint32_t kFront[] = {
    0x8F6A9003u, 0x94FE6AC1u, 0xBF88001Bu, 0xD7650014u, 0x000100C1u, 0xD7660014u, 0x000228C1u,
    0x93EAFF03u, 0x00040018u, 0xD7460014u, 0x04510C6Au, 0x1628289Cu, 0x36140A81u, 0x2C160A81u,
    0x7E140D0Au, 0x7E160D0Bu, 0xD54B000Cu, 0x03CDE90Au, 0xD54B000Du, 0x03C9EB0Bu, 0x7E1C0280u,
    0x7E1E02F2u, 0xD8380100u, 0x000B0A14u, 0xD8380302u, 0x000D0C14u, 0xD8380504u, 0x000F0E14u,
    0xD8340018u, 0x00000814u, 0xBF8CC07Fu, 0xBEFD2106u,
};

// GS lane t reads its three records (v0/v1 hold vertex index * ITEMSIZE 4), writes them to records
// 3t..3t+2 at 0x720, and after the barrier exports PRIM (3t, 3t+1, 3t+2). Lane n < 3 * GS threads
// exports POS0 = (x, y, 0, 1), POS1.z = instance and PARAM0 = (u, v, float(instance), 1). It counts
// its GS threads from its own wave's s3, so it is right for one-wave subgroups only (four vertices).
const uint32_t kBack[] = {
    0xBEFE04C1u, 0xBF8CC07Fu, 0xBF8A0000u, 0xD7650013u, 0x000100C1u, 0xD7660013u, 0x000226C1u,
    0x360400FFu, 0x0000FFFFu, 0x2C060090u, 0x360802FFu, 0x0000FFFFu, 0x2C040482u, 0x2C060682u,
    0x2C080882u, 0x938AFF03u, 0x00080008u, 0x7DA8260Au, 0xBF88004Au, 0x160A26FFu, 0x00000054u,
    0x1604049Cu, 0xD8DC0100u, 0x14000002u, 0xD8DC0302u, 0x16000002u, 0xD8DC0504u, 0x18000002u,
    0xD8D80018u, 0x1A000002u, 0xBF8CC07Fu, 0xD8340720u, 0x00001405u, 0xD8340724u, 0x00001505u,
    0xD8340728u, 0x00001605u, 0xD834072Cu, 0x00001705u, 0xD8340730u, 0x00001805u, 0xD8340734u,
    0x00001905u, 0xD8340738u, 0x00001A05u, 0x1606069Cu, 0xD8DC0100u, 0x14000003u, 0xD8DC0302u,
    0x16000003u, 0xD8DC0504u, 0x18000003u, 0xD8D80018u, 0x1A000003u, 0xBF8CC07Fu, 0xD834073Cu,
    0x00001405u, 0xD8340740u, 0x00001505u, 0xD8340744u, 0x00001605u, 0xD8340748u, 0x00001705u,
    0xD834074Cu, 0x00001805u, 0xD8340750u, 0x00001905u, 0xD8340754u, 0x00001A05u, 0x1608089Cu,
    0xD8DC0100u, 0x14000004u, 0xD8DC0302u, 0x16000004u, 0xD8DC0504u, 0x18000004u, 0xD8D80018u,
    0x1A000004u, 0xBF8CC07Fu, 0xD8340758u, 0x00001405u, 0xD834075Cu, 0x00001505u, 0xD8340760u,
    0x00001605u, 0xD8340764u, 0x00001705u, 0xD8340768u, 0x00001805u, 0xD834076Cu, 0x00001905u,
    0xD8340770u, 0x00001A05u, 0xBEFE04C1u, 0xBF8CC07Fu, 0xBF8A0000u, 0x930B830Au, 0x8F0C8C0Au,
    0x887C0C0Bu, 0xBF800000u, 0xBF900009u, 0x7DA8260Au, 0xBF880009u, 0x160C2683u, 0x4A0E0C81u,
    0x4A120C82u, 0xD76F0006u, 0x04191507u, 0xD76F0006u, 0x04192909u, 0xF8000941u, 0x00000006u,
    0xBEFE04C1u, 0x7DA8260Bu, 0xBF880018u, 0x160A269Cu, 0xD8D80720u, 0x14000005u, 0xD8D80724u,
    0x15000005u, 0xD8D80728u, 0x16000005u, 0xD8D8072Cu, 0x17000005u, 0xD8D80730u, 0x18000005u,
    0xD8D80734u, 0x19000005u, 0xD8D80738u, 0x1A000005u, 0xBF8CC07Fu, 0xF80000CFu, 0x19181716u,
    0xF80008D4u, 0x001A0000u, 0x7E360D1Au, 0x7E3802F2u, 0xF800020Fu, 0x1C1B1514u, 0xBF810000u,
};

// The linked program, or null when the front half is not recognised as linkable.
std::shared_ptr<const std::vector<uint32_t>> linked_program() {
    const VertexPrologInfo front = rdna2_vertex_prolog_info(kFront, std::size(kFront));
    if (!front.valid) return nullptr;
    return ngg_linked_chain(kFront, front.prefix_dwords, kBack, std::size(kBack));
}

struct SliceDraw {
    std::shared_ptr<const NggSubgroupDraw> draw;
    std::string why;
};

SliceDraw slice_draw(const RenderVkCtx& ctx, uint32_t instances, uint32_t slices) {
    static const ShaderResourceTable none;
    SliceDraw out;
    const auto program = linked_program();
    if (!program) {
        out.why = "the front half is not linked";
        return out;
    }
    NggSubgroupDrawRequest request;
    request.linked_code = program->data();
    request.dwords = program->size();
    request.resources = &none;
    request.shell.rsrc2_gs_lds_size = 8;   // 4096 bytes: records up to 0x720 + 28 * 64
    // The registers of the title's draw: onchip 0x10020040, GE_CNTL 0x8040, GE_MAX_OUTPUT 0xc0,
    // GS_MAX_VERT_OUT 3, ITEMSIZE 4; a four-vertex strip per instance.
    request.limits = decode_ngg_subgroup_limits(0x10020040u, 0x8040u, 0xc0u, 3u, 4u);
    request.shape.topology = NggInputTopology::TriangleStrip;
    request.shape.vertex_count = 4;
    request.shape.instance_count = instances;
    request.raster.topology = NggOutputTopology::TriangleList;
    request.raster.layer_from_pos1 = true;
    request.raster.layer_slices = slices;
    NggLayerRouteQuery query;
    query.topology = NggOutputTopology::TriangleList;
    query.layer_from_pos1 = true;
    query.shader_output_layer = ctx.shader_output_layer_enabled;
    query.geometry_shader = ctx.geometry_shader_enabled;
    request.raster.route = select_ngg_layer_route(query, &out.why);
    request.raster.count_violations = ngg_backend_counts_violations(ctx);
    request.diagnostic = {RecompileDiagnosticStage::Vertex, 0x3135ull};
    out.draw = build_ngg_subgroup_draw(request, &out.why);
    return out;
}

TEST(NggVolumeSliceGs, TheFrontHalfLinksUpToItsTransfer) {
    const VertexPrologInfo front = rdna2_vertex_prolog_info(kFront, std::size(kFront));
    ASSERT_TRUE(front.valid) << (front.refusal ? front.refusal : "none");
    EXPECT_EQ(front.prefix_dwords, std::size(kFront) - 1u);
    const auto program = linked_program();
    ASSERT_TRUE(program);
    EXPECT_EQ(program->size(), std::size(kFront) - 1u + std::size(kBack));
}

// Five instances into an eight-slice volume: slice k < 5 is covered completely by instance k alone,
// with its own coordinates and its own instance number; slices 5..7 keep the clear.
TEST(NggVolumeSliceGs, AnInstancedQuadFillsOneSlicePerInstance) {
    const RenderVkCtx& ctx = render_vk_ctx();
    if (!ctx.ok || !ctx.queue_supports_compute || !ctx.image_view_2d_on_3d)
        GTEST_SKIP() << "no backend device";
    if (!ctx.shader_output_layer_enabled && !ctx.geometry_shader_enabled)
        GTEST_SKIP() << "no layer route";
    constexpr uint32_t kInstances = 5, kSlices = 8;
    const SliceDraw slice = slice_draw(ctx, kInstances, kSlices);
    ASSERT_TRUE(slice.draw) << slice.why;
    EXPECT_EQ(slice.draw->plan.subgroups.size(), kInstances) << "instances are never packed";

    ResolvedPipelineState state;
    state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    state.has_viewport = true;
    state.viewport_y = static_cast<float>(kSize);
    state.viewport_w = static_cast<float>(kSize);
    state.viewport_h = -static_cast<float>(kSize);   // clip y = +1 is the top row
    BackendDraw draw;
    draw.ngg_subgroup = slice.draw;
    draw.fs = ngg_param_fragment(0, false);
    draw.ps = &state;
    BackendColorTarget target;
    target.persistent_id = 0x4e4747350001ull;
    target.load_existing = false;
    target.readback = true;
    target.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    target.volume_depth = kSlices;
    target.volume_first_slice = 0;
    target.volume_slice_count = kSlices;
    auto& stats = ngg_subgroup_backend_stats();
    const uint64_t invalid = stats.invalid_blocks.load(), culled = stats.layer_culled.load();
    const auto bytes = render_draws_rgba({draw}, kSize, kSize, nullptr, kClear, true, &target);
    ASSERT_EQ(bytes.size(), size_t{kSlices} * kSize * kSize * 16u);
    EXPECT_EQ(stats.invalid_blocks.load(), invalid) << "one GS_ALLOC_REQ per subgroup";
    EXPECT_EQ(stats.layer_culled.load(), culled);
    const auto* texels = reinterpret_cast<const float*>(bytes.data());
    for (uint32_t layer = 0; layer < kSlices; ++layer)
        for (uint32_t y = 0; y < kSize; ++y)
            for (uint32_t x = 0; x < kSize; ++x) {
                const float* p = texels + ((size_t{layer} * kSize + y) * kSize + x) * 4u;
                if (layer >= kInstances) {
                    ASSERT_EQ(p[0], -1.0f) << "slice " << layer << " (" << x << "," << y << ")";
                    continue;
                }
                ASSERT_NEAR(p[0], (static_cast<float>(x) + 0.5f) / kSize, 1e-4f) << layer;
                ASSERT_NEAR(p[1], (static_cast<float>(y) + 0.5f) / kSize, 1e-4f) << layer;
                ASSERT_NEAR(p[2], static_cast<float>(layer), 1e-4f)
                    << "slice " << layer << " holds another instance's quad";
            }
}

}   // namespace
