// test_texture_mip_render — generated mip chains bounded by the T#'s declared levels (#1272): a
// pixel shader samples at an explicit LOD (image_sample_l), and a 4x4 texture whose columns
// alternate red/blue is uploaded with declared_mip_levels=3. The box-filtered level 2 must sample
// as purple (the red/blue average) — impossible from any level-0 texel — while the default
// declared_mip_levels=1 keeps the historical single-level behavior (LOD clamps to 0) and level 0
// stays byte-intact through the chain upload. Fails without the mip-chain generation.
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <gtest/gtest.h>
#include "gpu/resources/shader_resources.hpp"
#include "fixtures/render_runner.h"
#include "gpu/recompiler/ir/image_mip_clamp_cases.hpp"
#include <array>
#include <bit>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace prosper::gpu;

static int fails = 0;
#define CHECK(c, m) EXPECT_TRUE(c) << (m)

TEST(TextureMipRender, Contract) {
    printf("== test_texture_mip_render ==\n");
    const uint32_t W = 64, H = 64;

    // Fullscreen-triangle VS (same words as test_texture_sample_render).
    const uint32_t vs[] = {
        0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u, 0x7E0C02F2u, 0x10020B01u,
        0x08020D01u, 0x10040B02u, 0x08040D02u, 0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
    };
    std::vector<uint32_t> vert = recompile_vertex(vs, sizeof(vs)/sizeof(vs[0]));
    CHECK(!vert.empty() && vert[0] == 0x07230203u, "recompiled fullscreen-triangle VS -> SPIR-V");

    // PS: v0 = literal u, v1 = literal v, v2 = literal LOD; image_sample_l v[4:7], v[0:2],
    // s[8:15], s[16:19] dim:2D dmask:0xf (word0 0xf0900f08 = the sample template's word with op
    // 0x24); exp mrt0 v4..v7. Literal dwords at indices 1 (u), 3 (v), 5 (lod) are patched per draw.
    const uint32_t ps_template[] = {
        0x7e0002ffu, 0x3e000000u,   // v_mov_b32 v0, <u>
        0x7e0202ffu, 0x3e000000u,   // v_mov_b32 v1, <v>
        0x7e0402ffu, 0x40000000u,   // v_mov_b32 v2, <lod>
        0xf0900f08u, 0x00820400u,   // image_sample_l v[4:7], v[0:2], s8, s16
        0xf800000fu, 0x07060504u,   // exp mrt0 v4..v7
        0xbf810000u,
    };
    ShaderResourceTable rt;
    { ShaderResource t{}; t.cls = ResourceClass::Texture; t.binding = 4; t.img_dim = 1;
      t.width = 4; t.height = 4; t.sgpr_base = 8; rt.resources.push_back(t); }

    // 4x4 RGBA8: columns alternate red/blue -> box-filtered level 1 (2x2) and level 2 (1x1) are
    // purple (128, 0, 128) — a value no level-0 texel contains.
    uint8_t texels[4 * 4 * 4];
    for (uint32_t y = 0; y < 4; y++) for (uint32_t x = 0; x < 4; x++) {
        uint8_t* t = &texels[(y * 4 + x) * 4];
        t[0] = (x & 1) ? 0 : 255; t[1] = 0; t[2] = (x & 1) ? 255 : 0; t[3] = 255;
    }

    auto render_at = [&](uint32_t u_bits, uint32_t v_bits, uint32_t lod_bits,
                         uint32_t declared_levels, uint8_t out_rgb[3]) -> bool {
        std::vector<uint32_t> ps(ps_template, ps_template + sizeof(ps_template)/sizeof(ps_template[0]));
        ps[1] = u_bits; ps[3] = v_bits; ps[5] = lod_bits;
        std::vector<uint32_t> frag = recompile_fragment(ps.data(), ps.size(), &rt);
        if (frag.empty() || frag[0] != 0x07230203u) return false;
        prosper::test::FrameResource resource;
        resource.binding = 4; resource.set = 1;
        resource.tex_rgba = texels; resource.tw = 4; resource.th = 4;
        resource.declared_mip_levels = declared_levels;
        resource.mip_filter = 0;      // NEAREST mip select: LOD 2.0 reads exactly level 2
        resource.max_lod = 8.0f;      // S# LOD clamp above the chain; the image level count clamps
        prosper::test::BackendDraw draw;
        draw.vs = vert; draw.fs = frag; draw.R = {resource}; draw.vcount = 3;
        std::vector<uint8_t> px = prosper::test::render_draws_rgba({draw}, W, H);
        if (px.size() != (size_t)W * H * 4) return false;
        const uint8_t* c = &px[((size_t)(H / 2) * W + W / 2) * 4];
        out_rgb[0] = c[0]; out_rgb[1] = c[1]; out_rgb[2] = c[2];
        return true;
    };

    const uint32_t U = 0x3e000000u /*0.125f -> texel column 0*/, LOD0 = 0x00000000u, LOD2 = 0x40000000u;
    uint8_t rgb[3];

    bool ok = render_at(U, U, LOD2, 3, rgb);
    printf("  lod2 declared=3 center=(%u,%u,%u)\n", ok?rgb[0]:0, ok?rgb[1]:0, ok?rgb[2]:0);
    CHECK(ok && rgb[0] > 0x60 && rgb[0] < 0xA0 && rgb[1] < 0x20 && rgb[2] > 0x60 && rgb[2] < 0xA0,
          "LOD 2 with a declared 3-level chain samples the box-filtered purple (fails without #1272)");

    ok = render_at(U, U, LOD0, 3, rgb);
    printf("  lod0 declared=3 center=(%u,%u,%u)\n", ok?rgb[0]:0, ok?rgb[1]:0, ok?rgb[2]:0);
    CHECK(ok && rgb[0] > 0xC0 && rgb[2] < 0x40,
          "LOD 0 still reads the untouched base level (red) through the chain upload");

    ok = render_at(U, U, LOD2, 1, rgb);
    printf("  lod2 declared=1 center=(%u,%u,%u)\n", ok?rgb[0]:0, ok?rgb[1]:0, ok?rgb[2]:0);
    CHECK(ok && rgb[0] > 0xC0 && rgb[2] < 0x40,
          "declared_mip_levels=1 (the default) keeps the historical single-level clamp-to-0 behavior");

    // CB_COLOR exposes one persistent Vulkan image per mip view. Build two deliberately different
    // renderer-owned levels (red level 0, green level 1), then sample them through one FrameResource
    // mip chain. Green at LOD 1 cannot come from the red base-level image and therefore proves the
    // backend copied the independent target instead of direct-binding mip 0. Leave level 2 absent;
    // black there proves the backend does not invent output for a producer that never ran.
    const uint8_t red_texels[4 * 4 * 4] = {
        255,0,0,255, 255,0,0,255, 255,0,0,255, 255,0,0,255,
        255,0,0,255, 255,0,0,255, 255,0,0,255, 255,0,0,255,
        255,0,0,255, 255,0,0,255, 255,0,0,255, 255,0,0,255,
        255,0,0,255, 255,0,0,255, 255,0,0,255, 255,0,0,255,
    };
    const uint8_t green_texels[2 * 2 * 4] = {
        0,255,0,255, 0,255,0,255, 0,255,0,255, 0,255,0,255,
    };
    auto make_lod_fragment = [&](uint32_t lod_bits) {
        std::vector<uint32_t> ps(
            ps_template, ps_template + sizeof(ps_template) / sizeof(ps_template[0]));
        ps[1] = U; ps[3] = U; ps[5] = lod_bits;
        return recompile_fragment(ps.data(), ps.size(), &rt);
    };
    const std::vector<uint32_t> lod0_frag = make_lod_fragment(LOD0);
    auto publish_target = [&](uint64_t id, const uint8_t* source,
                              uint32_t width, uint32_t height) {
        prosper::test::FrameResource resource;
        resource.binding = 4; resource.set = 1;
        resource.tex_rgba = source; resource.tw = width; resource.th = height;
        resource.mip_filter = 0;
        prosper::test::BackendDraw draw;
        draw.vs = vert; draw.fs = lod0_frag; draw.R = {resource}; draw.vcount = 3;
        prosper::test::BackendColorTarget target;
        target.persistent_id = id;
        target.load_existing = false;
        target.readback = false;
        prosper::test::render_draws_rgba(
            {draw}, width, height, nullptr, nullptr, false, &target,
            nullptr, nullptr, nullptr, nullptr, true, nullptr, false);
    };
    constexpr uint64_t MIP_TARGET0 = 0x1272001000ull;
    constexpr uint64_t MIP_TARGET1 = 0x1272002000ull;
    publish_target(MIP_TARGET0, red_texels, 4u, 4u);
    publish_target(MIP_TARGET1, green_texels, 2u, 2u);
    CHECK(prosper::test::find_persistent_color_target(
              MIP_TARGET0, 4u, 4u, VK_FORMAT_R8G8B8A8_UNORM) &&
              prosper::test::find_persistent_color_target(
                  MIP_TARGET1, 2u, 2u, VK_FORMAT_R8G8B8A8_UNORM),
          "independent CB_COLOR mip views remain renderer-owned and sampleable");
    auto render_assembled_lod = [&](uint32_t lod_bits, uint8_t out_rgb[3]) {
        prosper::test::FrameResource resource;
        resource.binding = 4; resource.set = 1;
        resource.tw = resource.th = 4u;
        resource.declared_mip_levels = 3u;
        resource.persistent_render_target_id = MIP_TARGET0;
        resource.persistent_render_target_mip_ids[0] = MIP_TARGET0;
        resource.persistent_render_target_mip_ids[1] = MIP_TARGET1;
        resource.persistent_render_target_mip_count = 3u;
        resource.mip_filter = 0;
        resource.max_lod = 8.0f;
        prosper::test::BackendDraw draw;
        draw.vs = vert; draw.fs = make_lod_fragment(lod_bits);
        draw.R = {resource}; draw.vcount = 3;
        const std::vector<uint8_t> px =
            prosper::test::render_draws_rgba({draw}, W, H);
        if (px.size() != static_cast<size_t>(W) * H * 4u) return false;
        const uint8_t* center =
            &px[(static_cast<size_t>(H / 2) * W + W / 2) * 4u];
        out_rgb[0] = center[0]; out_rgb[1] = center[1]; out_rgb[2] = center[2];
        return true;
    };
    ok = render_assembled_lod(0x3f800000u /*1.0f*/, rgb);
    CHECK(ok && rgb[1] > 0xC0 && rgb[0] < 0x40 && rgb[2] < 0x40,
          "assembled renderer mip chain samples the independent green level 1");
    ok = render_assembled_lod(LOD2, rgb);
    CHECK(ok && rgb[0] < 0x20 && rgb[1] < 0x20 && rgb[2] < 0x20,
          "missing final renderer mip remains black instead of fabricating guest output");

    // IMAGE_SAMPLE_D supplies [Ds/Dx, Dt/Dx, Ds/Dy, Dt/Dy, u, v]. Unit normalized-coordinate
    // gradients over a 4x4 texture select LOD 2, while the literal UV has zero implicit quad
    // derivatives and selects LOD 0. Purple therefore proves that the explicit Grad operands survive.
    const uint32_t ps_grad[] = {
        0x7e0002ffu, 0x3f800000u,   // v0 = Ds/Dx = 1
        0x7e020280u,                // v1 = Dt/Dx = 0
        0x7e040280u,                // v2 = Ds/Dy = 0
        0x7e0602ffu, 0x3f800000u,   // v3 = Dt/Dy = 1
        0x7e0802ffu, U,             // v4 = u = 0.125
        0x7e0a02ffu, U,             // v5 = v = 0.125
        0xf0880f08u, 0x00820600u,   // image_sample_d v[6:9], v[0:5], s8, s16, dmask:xyzw dim:2D
        0xf800000fu, 0x09080706u,   // exp mrt0 v6..v9
        0xbf810000u,
    };
    std::vector<uint32_t> grad_frag = recompile_fragment(
        ps_grad, sizeof(ps_grad) / sizeof(ps_grad[0]), &rt);
    prosper::test::FrameResource grad_resource;
    grad_resource.binding = 4; grad_resource.set = 1;
    grad_resource.tex_rgba = texels; grad_resource.tw = 4; grad_resource.th = 4;
    grad_resource.declared_mip_levels = 3;
    grad_resource.mip_filter = 0;
    grad_resource.max_lod = 8.0f;
    prosper::test::BackendDraw grad_draw;
    grad_draw.vs = vert; grad_draw.fs = grad_frag; grad_draw.R = {grad_resource}; grad_draw.vcount = 3;
    std::vector<uint8_t> grad_px = grad_frag.empty() ? std::vector<uint8_t>{}
        : prosper::test::render_draws_rgba({grad_draw}, W, H);
    const uint8_t* grad_center = grad_px.size() == (size_t)W * H * 4
        ? &grad_px[((size_t)(H / 2) * W + W / 2) * 4] : nullptr;
    printf("  sample_d unit-grad center=(%u,%u,%u)\n",
           grad_center ? grad_center[0] : 0, grad_center ? grad_center[1] : 0,
           grad_center ? grad_center[2] : 0);
    CHECK(!grad_frag.empty() && grad_center &&
              grad_center[0] > 0x60 && grad_center[0] < 0xA0 &&
              grad_center[1] < 0x20 && grad_center[2] > 0x60 && grad_center[2] < 0xA0,
          "IMAGE_SAMPLE_D unit gradients select LOD 2 instead of the literal UV's implicit LOD 0");

    // IMAGE_SAMPLE_CD (0x68, llvm-mc gfx1030: 0xf1a00f08 = "image_sample_cd v[6:9], v[0:5],
    // s[8:15], s[16:19] dmask:0xf dim:2D") takes the same [Ds/Dx, Dt/Dx, Ds/Dy, Dt/Dy, u, v]
    // operands. The gradients here are quad-uniform (literals), where the coarse form's per-quad
    // LOD and Grad's per-invocation LOD agree, so it must select LOD 2 (purple) exactly as
    // IMAGE_SAMPLE_D does. Before #4808 it had no lowering and the program was refused.
    std::vector<uint32_t> ps_coarse_grad(ps_grad, ps_grad + sizeof(ps_grad) / sizeof(ps_grad[0]));
    ps_coarse_grad[10] = 0xf1a00f08u;
    ASSERT_EQ(ps_grad[10], 0xf0880f08u) << "the sample_d word the sample_cd arm replaces";
    std::vector<uint32_t> coarse_frag =
        recompile_fragment(ps_coarse_grad.data(), ps_coarse_grad.size(), &rt);
    prosper::test::BackendDraw coarse_draw = grad_draw;
    coarse_draw.fs = coarse_frag;
    std::vector<uint8_t> coarse_px = coarse_frag.empty()
                                         ? std::vector<uint8_t>{}
                                         : prosper::test::render_draws_rgba({coarse_draw}, W, H);
    const uint8_t* coarse_center = coarse_px.size() == (size_t)W * H * 4
                                       ? &coarse_px[((size_t)(H / 2) * W + W / 2) * 4]
                                       : nullptr;
    printf("  sample_cd unit-grad center=(%u,%u,%u)\n", coarse_center ? coarse_center[0] : 0,
           coarse_center ? coarse_center[1] : 0, coarse_center ? coarse_center[2] : 0);
    CHECK(!coarse_frag.empty(), "IMAGE_SAMPLE_CD recompiles (it was refused before #4808)");
    CHECK(coarse_center && coarse_center[0] > 0x60 && coarse_center[0] < 0xA0 &&
              coarse_center[1] < 0x20 && coarse_center[2] > 0x60 && coarse_center[2] < 0xA0,
          "IMAGE_SAMPLE_CD quad-uniform unit gradients select LOD 2 like IMAGE_SAMPLE_D");

    // The seven siblings (llvm-mc gfx1030, same operands, dim:2D) add a clamp, a dref or a packed
    // offset to the address, so the six-dword layout above would read the wrong VGPRs. Each must
    // stay refused: widening the opcode test to the 0x68-0x6f range would pass every arm above
    // and silently mis-sample these.
    struct CdSibling {
        const char* name;
        uint32_t word0;
    };
    for (const CdSibling& sibling :
         {CdSibling{"image_sample_cd_cl", 0xf1a40f08u}, CdSibling{"image_sample_c_cd", 0xf1a80f08u},
          CdSibling{"image_sample_c_cd_cl", 0xf1ac0f08u},
          CdSibling{"image_sample_cd_o", 0xf1b00f08u},
          CdSibling{"image_sample_cd_cl_o", 0xf1b40f08u},
          CdSibling{"image_sample_c_cd_o", 0xf1b80f08u},
          CdSibling{"image_sample_c_cd_cl_o", 0xf1bc0f08u}}) {
        std::vector<uint32_t> ps_sibling = ps_coarse_grad;
        ps_sibling[10] = sibling.word0;
        CHECK(recompile_fragment(ps_sibling.data(), ps_sibling.size(), &rt).empty(),
              std::string(sibling.name) + " stays refused: its address layout is not _d's");
    }

    // An identity gradient on a square texture cannot distinguish the required
    // [Ds/Dx, Dt/Dx, Ds/Dy, Dt/Dy] grouping from its transpose. Use a non-square 8x2 texture and
    // put the only derivative in Dt/Dx: correctly grouped it spans 2*.25=.5 texels and selects
    // mip 0 (red); the erroneous {Ds/Dx,Ds/Dy}/{Dt/Dx,Dt/Dy} grouping puts it in S, spans
    // 8*.25=2 texels, and selects mip 1 (purple).
    uint8_t asym_texels[8 * 2 * 4];
    for (uint32_t y = 0; y < 2; y++) for (uint32_t x = 0; x < 8; x++) {
        uint8_t* t = &asym_texels[(y * 8 + x) * 4];
        t[0] = (x & 1) ? 0 : 255; t[1] = 0; t[2] = (x & 1) ? 255 : 0; t[3] = 255;
    }
    ShaderResourceTable asym_rt;
    { ShaderResource t{}; t.cls = ResourceClass::Texture; t.binding = 4; t.img_dim = 1;
      t.width = 8; t.height = 2; t.sgpr_base = 8; asym_rt.resources.push_back(t); }
    const uint32_t ps_asym_grad[] = {
        0x7e000280u,                // v0 = Ds/Dx = 0
        0x7e0202ffu, 0x3e800000u,   // v1 = Dt/Dx = 0.25
        0x7e040280u,                // v2 = Ds/Dy = 0
        0x7e060280u,                // v3 = Dt/Dy = 0
        0x7e0802ffu, 0x3d800000u,   // v4 = u = 0.0625 (level-0 texel 0 center)
        0x7e0a02ffu, 0x3e800000u,   // v5 = v = 0.25   (level-0 texel 0 center)
        0xf0880f08u, 0x00820600u,   // image_sample_d v[6:9], v[0:5], s8, s16, dmask:xyzw dim:2D
        0xf800000fu, 0x09080706u,   // exp mrt0 v6..v9
        0xbf810000u,
    };
    std::vector<uint32_t> asym_frag = recompile_fragment(
        ps_asym_grad, sizeof(ps_asym_grad) / sizeof(ps_asym_grad[0]), &asym_rt);
    prosper::test::FrameResource asym_resource = grad_resource;
    asym_resource.tex_rgba = asym_texels; asym_resource.tw = 8; asym_resource.th = 2;
    prosper::test::BackendDraw asym_draw;
    asym_draw.vs = vert; asym_draw.fs = asym_frag; asym_draw.R = {asym_resource}; asym_draw.vcount = 3;
    std::vector<uint8_t> asym_px = asym_frag.empty() ? std::vector<uint8_t>{}
        : prosper::test::render_draws_rgba({asym_draw}, W, H);
    const uint8_t* asym_center = asym_px.size() == (size_t)W * H * 4
        ? &asym_px[((size_t)(H / 2) * W + W / 2) * 4] : nullptr;
    printf("  sample_d asymmetric-grad center=(%u,%u,%u)\n",
           asym_center ? asym_center[0] : 0, asym_center ? asym_center[1] : 0,
           asym_center ? asym_center[2] : 0);
    CHECK(!asym_frag.empty() && asym_center &&
              asym_center[0] > 0xC0 && asym_center[1] < 0x20 && asym_center[2] < 0x40,
          "IMAGE_SAMPLE_D keeps asymmetric Dt/Dx in the T component of Grad X (#1400)");

    EXPECT_EQ(fails, 0);
}

// IMAGE_LOAD_MIP of a level that the shader names, from levels that the renderer drew. Sonic
// Frontiers' lighting reads its RG32F shadow pyramid this way.
TEST(TextureMipRender, ALoadedLevelIsTheOneTheRendererDrew) {
    namespace test = prosper::test;
    if (!test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    const uint32_t vs[] = {
        0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
        0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
        0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
    };
    const std::vector<uint32_t> vert = recompile_vertex(vs, std::size(vs));
    constexpr VkFormat kFormat = VK_FORMAT_R32G32_SFLOAT;
    constexpr uint64_t kLevel0 = 0x1272101000ull, kLevel1 = 0x1272102000ull;

    // v0 = red, v1 = green; exp mrt0
    const auto solid = [&](float red, float green) {
        const uint32_t code[] = {0x7e0002ffu, std::bit_cast<uint32_t>(red),
                                 0x7e0202ffu, std::bit_cast<uint32_t>(green),
                                 0x7e0402f2u, 0xf800000fu,
                                 0x02020100u, 0xbf810000u};
        test::BackendDraw draw;
        draw.vs = vert;
        draw.fs = recompile_fragment(code, std::size(code));
        draw.vcount = 3;
        return draw;
    };
    const auto draw_level = [&](uint64_t id, uint32_t size,
                                const std::vector<test::BackendDraw>& draws) {
        test::BackendColorTarget target;
        target.persistent_id = id;
        target.format = kFormat;
        target.load_existing = target.readback = false;
        test::render_draws_rgba(draws, size, size, nullptr, nullptr, false, &target, nullptr,
                                nullptr, nullptr, nullptr, true, nullptr, false);
    };
    draw_level(kLevel0, 8, {solid(1, 0)});
    // Level 1 is green, and yellow from texel (2,2) on.
    test::BackendDraw corner = solid(1, 1);
    ResolvedPipelineState scissored;
    scissored.topology = 3;   // a triangle list
    scissored.color_write_mask = 0xf;
    scissored.has_scissor = true;
    scissored.scissor_left = scissored.scissor_top = 2;
    scissored.scissor_right = scissored.scissor_bottom = 4;
    corner.ps = &scissored;
    draw_level(kLevel1, 4, {solid(0, 1), corner});

    ShaderResourceTable table;
    // A real chain's placement; the draw below binds two small levels in its place.
    test::ir::image_mip_clamp::Geometry geometry = test::ir::image_mip_clamp::kAllTail64R32;
    geometry.format = DataFormat::Float32;
    ShaderResource texture =
        test::ir::image_mip_clamp::texture(geometry.max_mip + 1, 0x1272100000ull, geometry);
    texture.binding = 4;
    texture.sgpr_base = 8;
    table.resources.push_back(texture);
    // The colour of texel (at, at) of `level`: image_load_mip v[4:7], v[0:2], s[8:15] dim:2D
    const auto load = [&](uint32_t level, uint32_t at) -> std::array<int, 2> {
        const uint32_t code[] = {0x7e000280u + at, 0x7e020280u + at, 0x7e040280u + level,
                                 0xf0040f08u,      0x00020400u,      0xf800000fu,
                                 0x07060504u,      0xbf810000u};
        test::FrameResource resource;
        resource.binding = 4;
        resource.set = 1;
        resource.tw = resource.th = 8;
        resource.texture_format = kFormat;
        resource.persistent_render_target_id = kLevel0;
        resource.persistent_render_target_mip_ids[0] = kLevel0;
        resource.persistent_render_target_mip_ids[1] = kLevel1;
        resource.declared_mip_levels = resource.persistent_render_target_mip_count = 2;
        test::BackendDraw draw;
        draw.vs = vert;
        draw.fs = recompile_fragment(code, std::size(code), &table);
        draw.R = {resource};
        draw.vcount = 3;
        if (draw.fs.empty()) return {-1, -1};
        const auto pixels = test::render_draws_rgba({draw}, 4, 4);
        if (pixels.size() != 64) return {-2, -2};
        return {pixels[0], pixels[1]};
    };
    using Colour = std::array<int, 2>;
    EXPECT_EQ(load(0, 1), (Colour{255, 0}));
    EXPECT_EQ(load(1, 1), (Colour{0, 255}));
    EXPECT_EQ(load(1, 2), (Colour{255, 255}));
    // Nothing drew level 2. Its texel (1,1) lies over level 1's (2,2), and its (0,0) over (0,0).
    EXPECT_EQ(load(2, 1), (Colour{255, 255}));
    EXPECT_EQ(load(2, 0), (Colour{0, 255}));
    EXPECT_EQ(load(9, 0), (Colour{0, 255})) << "past the last declared level";

    // A block-compressed chain has no plan for compute. A draw uploads one, and asks the image.
    ShaderResource& blocks = table.resources.front();
    blocks.format = DataFormat::Bc1;
    blocks.num_components = 4;
    ASSERT_EQ(prosper::gpu::shader_resource_compute_mip_chain_levels(blocks), 1u);
    EXPECT_EQ(load(0, 1), (Colour{255, 0}));
    EXPECT_EQ(load(1, 2), (Colour{255, 255}));
}
