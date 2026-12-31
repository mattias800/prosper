// image_sampled_accesses.cpp — the sampled-image accesses, by shape (image_case_routes.hpp).
#include "gpu/recompiler/ir/lower/image_case_routes.hpp"

#include "gpu/recompiler/ir/lower/image_coordinates_lowering.hpp"
#include "gpu/recompiler/ir/lower/image_cube_coordinates_lowering.hpp"
#include "gpu/recompiler/ir/lower/image_d16_lowering.hpp"
#include "gpu/recompiler/ir/lower/image_gather_layer_lowering.hpp"
#include "gpu/recompiler/ir/lower/image_mip_clamp_lowering.hpp"
#include "gpu/recompiler/ir/lower/image_operand_coordinates_lowering.hpp"
#include "gpu/recompiler/ir/ops/image_cube_coordinates.hpp"
#include "gpu/resources/cube_sampling.hpp"

namespace prosper::gpu::ir {

bool ImageCaseRoutes::reads_cube_image() const {
    const bool compute_program =
        b.is_compute && !b.ngg_workgroup_shell && !b.ngg_one_lane && !b.is_fragment_packet();
    return !uint_texture && (!compute_program || res->heap_records) &&
           draw_samples_cube_image(*res);
}

std::optional<bool> ImageCaseRoutes::sample_cube(uint32_t (&out)[4]) {
    // Cube-processed coordinates encode face selection and a normalized in-face pair;
    // no axis is a plain texel coordinate. FORCE_UNNORMALIZED on this combination has no
    // representable generic meaning, so keep it fail-visible instead of scaling a face.
    if (normalize_sampler_coordinates) { return refuse_here(); }
    // CUBE sample (#273 — DOLL's title post PSes sample their reflection probes /
    // skybox with `image_sample_l ..., dim:CUBE`). The compiled coords are the standard
    // AMD cube-processed form (Mesa ac_prepare_cube_coords): vaddr = { sc*rcp(|ma|)+1.5,
    // tc*rcp(|ma|)+1.5, face_id [, lod] } — face coords centered at 1.5 (span [1,2]),
    // face id an integral float from v_cubeid. A draw's colour cube is a real cube image
    // (cube_sampling.hpp), and so are a heap's. The others and those of compute are uploaded as
    // SIX FACES STACKED VERTICALLY in one 2D image (w x 6h — see the live_renderer cube
    // path), so the sample lowers to a plain 2D sample at u = x-1, v = (face + clamp
    // (y-1)) / 6 at base LOD (mips aren't uploaded; a >0 LOD clamps to the one level).
    // The in-face clamp stops bilinear bleed across face seams. CONFIDENCE: MED — the
    // coordinate convention is Mesa-verified; face memory layout is validated visually.
    if (!is_sample && !is_sample_l && !is_sample_lz && !is_sample_b && !is_sample_c_lz) {
        return refuse_here();
    }
    // Modifier-first order: _b carries bias in vaddr0; _c_lz carries DREF there.
    const uint32_t ci = (is_sample_b || is_sample_c_lz) ? 1u : 0u;
    if (!is_sample_c_lz && reads_cube_image()) {
        // A real cube image with the game's own levels: how rough a reflection is selects the level.
        const auto read = [&](uint32_t k) { return vread(cvg(k)); };
        const bool array = draw_samples_cube_array(*res);
        std::array<uint32_t, 3> direction{};
        uint32_t which_cube = 0;
        if (array) {
            const auto at = ir::emit_image_cube_array_coordinates(b, ci, read);
            direction = {at[0], at[1], at[2]};
            which_cube = at[3];
        } else {
            direction = ir::emit_image_cube_direction(b, ci, read);
        }
        const uint32_t level = is_sample_l   ? vread(cvg(3))
                               : is_sample_b ? vread(cvg(0))
                                             : b.uconst(0);
        if (!b.declare_texture(res->binding, Dim_Cube, false, array)) { return refuse_here(); }
        b.image_sample_cube(res->binding, direction,
                            is_sample     ? SpirvCompute::CubeLevel::Implicit
                            : is_sample_b ? SpirvCompute::CubeLevel::Bias
                                          : SpirvCompute::CubeLevel::Explicit,
                            level, out, which_cube);
        return std::nullopt;
    }
    const auto cube =
        ir::lower_image_cube_coordinates(b, ci, [&](uint32_t k) { return vread(cvg(k)); });
    const uint32_t uf = cube[0], v6 = cube[3];
    if (is_sample_c_lz) {
        // Point-light shadow maps use the same cube-processed coordinates as ordinary
        // samples, with DREF prepended: [dref, x, y, face]. The renderer uploads cube
        // faces as one vertical 2D stack, so compare the transformed face coordinate
        // manually through its ordinary non-compare sampler (#1167/#1169).
        if (uint_texture || !res->depth_compare) { return refuse_here(); }
        if (!b.declare_texture(res->binding, Dim_2D, false, array_contract.declared_arrayed)) {
            return refuse_here();
        }
        b.image_sample_dref_manual_2d(res->binding, uf, v6, vread(cvg(0)), res->depth_compare_func,
                                      res->mag_filter != 0u, res->addr_uvw[0], res->addr_uvw[1],
                                      res->border_color_type, out);
    } else {
        if (!b.declare_texture(res->binding, Dim_2D, uint_texture,
                               array_contract.declared_arrayed)) {
            return refuse_here();
        }
        b.image_sample_lod_2d(res->binding, uf, v6, b.uconst(0), out);
    }
    return std::nullopt;
}

std::optional<bool> ImageCaseRoutes::sample_volume(uint32_t (&out)[4]) {
    // 3D: implicit-LOD / explicit-LOD / LOD-0 sample, or an integer texel FETCH
    // (image_load — DOLL's color-grade 3D LUT, #273). Explicit LOD lowers with the
    // guest level, as the 2D path does: a single-level view's image holds one mip,
    // so a nonzero LOD clamps to the selected level, while a materialized chain
    // addresses each declared level (#4842). Integer FETCH out-of-range semantics
    // stay distinct from sampling clamps.
    if (!is_sample && !is_sample_l && !is_sample_lz && !is_load) { return refuse_here(); }
    if (!b.declare_texture(res->binding, Dim_3D, uint_texture)) { return refuse_here(); }
    // ir/ops/image_coordinates.cpp; the reader keeps the MIMG source proof per slot.
    const auto coords3 = ir::lower_image_coordinates(
        b, ok,
        {3,
         in.mimg_a16 ? ir::ImageCoordinateForm::Packed16 : ir::ImageCoordinateForm::Separate,
         !is_load && normalize_sampler_coordinates,
         {res->width, res->height, res->depth}},
        [&](uint32_t k) { return vread(cvg(k)); });
    const uint32_t cu = coords3[0], cv = coords3[1], cw = coords3[2];
    if (is_sample)
        b.image_sample_3d(res->binding, cu, cv, cw, out);
    else if (is_load && dynamic_mip_load && materialized_mip_levels > 1u) {
        const uint32_t requested = vread(static_cast<int>(dynamic_mip_vgpr));
        const uint32_t lod = ir::lower_image_mip_clamp(b, requested, materialized_mip_levels);
        if (b.is_compute && !b.ngg_workgroup_shell)
            b.image_fetch_3d(res->binding, cu, cv, cw, out, lod);
        else
            b.image_fetch_3d_held_lod(res->binding, cu, cv, cw, lod, out);
    } else if (is_load)
        b.image_fetch_3d(res->binding, cu, cv, cw, out);
    else if (is_sample_l)
        b.image_sample_lod_3d(res->binding, cu, cv, cw, vread(cvg(3)), out);
    else
        b.image_sample_lod_3d(res->binding, cu, cv, cw, b.uconst(0), out);   // _lz: base level
    return std::nullopt;
}

std::optional<bool> ImageCaseRoutes::sample_compare(uint32_t (&out)[4]) {
    const ir::LegacyImageSpatialNormalizer normalized_spatial{b, ok, normalize_sampler_coordinates};
    // Astro Bot shadow/visibility packet (opcode 0x2f, dim 2D_ARRAY, NSA). ISA 8.2.5
    // vaddr order is "{offset}{bias}{z-compare}{derivative}{body}" — the z-compare
    // reference PRECEDES the coordinates, so SAMPLE_C_LZ 2D_ARRAY reads
    // [dref, u, v, slice] (the same modifier-first rule the _b/_o paths already use).
    // The earlier [u,v,layer,dref] mapping rotated every operand (#883).
    // EVIDENCE: no rendered-frame validation exists for either order — Astro crashes
    // in engine init before it reaches shadow rendering (#825), and the prior
    // "[u,v,layer,dref]" comment was an un-round-tripped interpretation of the packet,
    // not a captured/disassembled fact. This order is grounded in the ISA plus an
    // llvm-mc gfx1030 round-trip of a canonical c_lz 2D_ARRAY NSA packet
    // (image_sample_c_lz v5, [v10,v11,v12,v13], ... = 0xf0bc012a 0x0040050a 0x000d0c0b:
    // four consecutive address VGPRs, dref at slot 0 per 8.2.5) and LLVM's own
    // llvm.amdgcn.image.sample.c.lz lowering (dref before coords). CONFIDENCE: MED —
    // the #825 lane must re-validate against a real rendered shadow once it lights up.
    // Integer views are not legal for this lowering, and a non-shadow S# means the
    // provenance drifted; reject rather than silently turning a comparison sample into
    // an ordinary color read.
    if (uint_texture || !res->depth_compare) { return refuse_here(); }
    if (in.mimg_dim == 5u) {
        if (b.is_compute) {
            // Compute has a backend-reflected 2D-array path. Preserve [dref,u,v,slice]
            // and perform the comparison manually over an ordinary color sampler, so no
            // compare-sampler/Dref Vulkan contract is required. Astro Bot's world-map
            // visibility shader selects among sixteen depth layers here.
            if (!b.declare_texture(res->binding, Dim_2D, false, true)) { return refuse_here(); }
            b.image_sample_dref_manual_2d(
                res->binding, normalized_spatial(vread(cvg(1)), res->width),
                normalized_spatial(vread(cvg(2)), res->height), vread(cvg(0)),
                res->depth_compare_func, res->mag_filter != 0u, res->addr_uvw[0], res->addr_uvw[1],
                res->border_color_type, out, true, vread(cvg(3)));
        } else {
            // #325: the graphics fallback used to declare a base-slice 2D image here,
            // "until its resource uploader can create matching array views". It now
            // does -- but ONLY for resources the uploader actually uploads as arrays,
            // which is what res_arrayed answers. A DIM=5 instruction is not sufficient:
            // this title's shadow maps are declared img_dim 5 with **depth 1**, so they
            // are uploaded as plain 2D, and declaring them Arrayed produced
            // VUID-vkCmdDraw-viewType-07752 (caught by tools/vkval, not by ctest --
            // validation errors do not fail a test).
            if (!b.declare_texture(res->binding, Dim_2D, false, array_contract.declared_arrayed)) {
                return refuse_here();
            }
            b.image_sample_dref_manual_2d(
                res->binding, normalized_spatial(vread(cvg(1)), res->width),
                normalized_spatial(vread(cvg(2)), res->height), vread(cvg(0)),
                res->depth_compare_func, res->mag_filter != 0u, res->addr_uvw[0], res->addr_uvw[1],
                res->border_color_type, out, array_contract.declared_arrayed, vread(cvg(3)));
        }
    } else if (in.mimg_dim == 1u) {
        // Plain 2D form (Blue Prince's lit-material PSes, #1271: 436 rejects/run, all
        // op 0x2f dim 1 dmask 0x1 — the entire shadowed lighting pass dropped and the
        // scene rendered unattenuated/blown-out). Same 8.2.5 vaddr order with no array
        // slice: [dref, u, v]. Lowered as a manual compare against the color-sampled
        // shadow map (see image_sample_dref_manual_2d for why not a compare sampler).
        if (!b.declare_texture(res->binding, Dim_2D, false, array_contract.declared_arrayed)) {
            return refuse_here();
        }
        b.image_sample_dref_manual_2d(
            res->binding, normalized_spatial(vread(cvg(1)), res->width),
            normalized_spatial(vread(cvg(2)), res->height), vread(cvg(0)), res->depth_compare_func,
            res->mag_filter != 0u, res->addr_uvw[0], res->addr_uvw[1], res->border_color_type, out);
    } else {
        return refuse_here();
    }
    for (uint32_t& value : out) value = b.unless_no_heap_texture(res->binding, value);
    return std::nullopt;
}

std::optional<bool> ImageCaseRoutes::gather(uint32_t (&out)[4]) {
    if (is_gather && !(res->declared_mip_levels == 1u || !b.is_fragment)) { return refuse_here(); }
    // gather4 dmask selects ONE channel (must be a single bit); the result is always the
    // four texels of that channel, with gather order preserved. D16 changes only the
    // physical VDATA layout: the four fp16 results occupy two consecutive VGPRs. GTA V's
    // FSR1 EASU shaders consume those packed halves with VOP3P; writing four f32 VGPRs
    // clobbers the following temporaries and turns an otherwise intact scene into bands.
    uint32_t dm = in.mimg_dmask;
    if (dm != 1u && dm != 2u && dm != 4u && dm != 8u) { return refuse_here(); }
    uint32_t comp = dm == 1u ? 0u : dm == 2u ? 1u : dm == 4u ? 2u : 3u;
    if (!b.declare_texture(res->binding, Dim_2D, uint_texture, array_contract.declared_arrayed)) {
        return refuse_here();
    }
    // Floating-point arrays carry an independent layer after the spatial
    // coordinates. cvg preserves both consecutive and NSA address layouts. The
    // gather's signed spatial offset must not translate or normalize that layer.
    ir::ImageOperandCoordinateNormalizer coord{b, ok, normalize_sampler_coordinates};
    const bool compares = is_gather_c_lz || is_gather_c_lz_o;
    // The compare function comes with the sampler. Without it there is nothing to compare with.
    if (compares && (uint_texture || !res->depth_compare || dm != 1u)) { return refuse_here(); }
    const bool has_offset = is_gather_lz_o || is_gather_c_lz_o;
    const uint32_t first = (has_offset ? 1u : 0u) + (compares ? 1u : 0u);
    const uint32_t layer =
        ir::lower_image_gather_layer(b, array_contract.gather_has_layer, first + 2u,
                                     [&](uint32_t slot) { return vread(cvg(slot)); });
    // The address is [packed offset] [reference] u, v [layer].
    if (has_offset)
        b.image_gather_offset_2d(res->binding, coord(vread(cvg(first)), res->width),
                                 coord(vread(cvg(first + 1u)), res->height), comp, vread(cvg(0)),
                                 out, layer);
    else if (is_gather_l) {   // vaddr order: [u, v, [layer], lod]
        const GatherLodTerms terms = gather_lod_terms(*res);
        if (terms.blends_levels) {
            b.stage_reject_pc = in.pc;
            b.stage_reject_reason = "gather-level-between-sampler-limits";
            return refuse_here();
        }
        b.image_gather_lod_2d(res->binding, coord(vread(cvg(0)), res->width),
                              coord(vread(cvg(1)), res->height),
                              vread(cvg(in.mimg_dim == 5u ? 3u : 2u)), terms, comp, out, layer);
    } else
        b.image_gather_2d(res->binding, coord(vread(cvg(first)), res->width),
                          coord(vread(cvg(first + 1u)), res->height), comp, out, layer);
    if (compares) {
        const uint32_t reference = vread(cvg(first - 1u));
        for (uint32_t& texel : out)
            texel = b.unless_no_heap_texture(
                res->binding,
                b.image_dref_compare_bits(b.bcf(texel), reference, res->depth_compare_func));
    }
    int vd = in.dst.value;
    if (in.mimg_d16) {
        if (!d16_float_resource) { return refuse_here(); }
        for (uint32_t word = 0; word < 2; ++word) {
            const uint32_t old = vreg_old(b, rs, vd + static_cast<int>(word));
            rs.vreg[vd + static_cast<int>(word)] = ir::lower_image_d16_gather_word(b, out, word);
            predicate_write(b, rs, vd + static_cast<int>(word), old);
        }
    } else {
        for (uint32_t c = 0; c < 4; c++) {
            uint32_t old = vreg_old(b, rs, vd + static_cast<int>(c));
            rs.vreg[vd + static_cast<int>(c)] = out[c];
            predicate_write(b, rs, vd + static_cast<int>(c), old);
        }
    }
    return true;
}

std::optional<bool> ImageCaseRoutes::sample_planar(uint32_t (&out)[4]) {
    const bool load_2d_array = (b.is_compute || array_contract.graphics_declared_array) &&
                               in.opcode == 0x00 && in.mimg_dim == 5u && res->img_dim == 5u;
    const bool mip_load_2d_array =
        b.is_compute && is_zero_mip_load && in.mimg_dim == 5u && res->img_dim == 5u;
    // #325: array SAMPLE was restricted to compute. Nothing about an array slice is
    // compute-specific -- the restriction recorded where it was first needed, not a
    // constraint -- and graphics paid for it: Tomb Raider I-III Remastered textures its
    // entire world from ONE 256-slice array, so every world surface sampled slice 0 and
    // rendered flat. Measured on a captured Croft Manor frame, zeroing slices 1..255
    // changed 0.0% of pixels while zeroing all 256 changed 62.9%.
    // `array_contract.resource_arrayed` and not `img_dim == 5` alone: the uploader arrays a resource only
    // when it is ALSO multi-layer with a supported BC/Float32 format. Keying only
    // on img_dim would declare Arrayed for depth-1 or unsupported-format resources
    // that receive a plain 2D view -- the same failure as the
    // hardcoded flag two branches up, at a different site. Compute keeps its own path:
    // it picks the view from the SPIR-V reflection, so it is not bound by that.
    const bool array_sample = in.mimg_dim == 5u &&
                              (b.is_compute || array_contract.resource_arrayed) &&
                              res->img_dim == 5u && (is_sample || is_sample_l || is_sample_lz);
    const bool host_array = load_2d_array || mip_load_2d_array || array_sample || msaa_array_fetch;
    if (!b.declare_texture(res->binding, Dim_2D, uint_texture,
                           host_array || array_contract.declared_arrayed)) {
        return refuse_here();
    }
    ir::ImageOperandCoordinateNormalizer operand_spatial{b, ok, normalize_sampler_coordinates};
    // The layer of a DIM=2D_ARRAY address; any other instruction reads layer 0.
    const auto slice_at = [&](int address) { return in.mimg_dim == 5u ? vread(cvg(address)) : 0u; };
    if (msaa_array_fetch || load_2d_array || mip_load_2d_array) {
        // The level that IMAGE_LOAD_MIP names behind the layer, as in the plain 2D fetch below.
        const uint32_t level =
            mip_load_2d_array && dynamic_mip_load && materialized_mip_levels > 1u
                ? ir::lower_image_mip_clamp(b, vread(static_cast<int>(dynamic_mip_vgpr)),
                                            materialized_mip_levels)
                : 0u;
        const auto at = ir::lower_image_coordinates(
            b, ok,
            {3,
             in.mimg_a16 ? ir::ImageCoordinateForm::Packed16 : ir::ImageCoordinateForm::Separate,
             false,
             {}},
            [&](uint32_t k) { return vread(cvg(k)); });
        b.image_fetch_2d_array(res->binding, at[0], at[1], at[2], out, level);
    } else if (array_sample) {
        // All three retain the 2D-array slice in the SPIR-V coordinate. SAMPLE_LZ
        // resolves level zero and SAMPLE_L carries its own LOD, so both take the
        // explicit-LOD form. Plain SAMPLE must NOT: in a fragment stage its LOD comes
        // from quad derivatives, and forcing level zero there would sample the base mip
        // across every textured surface -- correct in compute, wrong on a wall.
        // image_sample_2d_array picks implicit or explicit by stage exactly as the
        // non-array image_sample_2d does, so compute behaviour is preserved bit for bit.
        const uint32_t au = operand_spatial(vread(cvg(0)), res->width);
        const uint32_t av = operand_spatial(vread(cvg(1)), res->height);
        const uint32_t layer = vread(cvg(2));
        if (is_sample)
            b.image_sample_2d_array(res->binding, au, av, layer, out);
        else
            b.image_sample_lod_2d_array(res->binding, au, av, layer,
                                        is_sample_l ? vread(cvg(3)) : b.uconst(fbits(0.0f)), out);
    } else if (is_sample_b) {   // vaddr order for _b: [bias, u, v, slice]
        b.image_sample_bias_2d(res->binding, operand_spatial(vread(cvg(1)), res->width),
                               operand_spatial(vread(cvg(2)), res->height), vread(cvg(0)), out,
                               slice_at(3));
    } else if (is_sample_o) {   // vaddr order for _o: [packed offset, u, v, slice]
        b.image_sample_offset_2d(res->binding, operand_spatial(vread(cvg(1)), res->width),
                                 operand_spatial(vread(cvg(2)), res->height), vread(cvg(0)), out,
                                 slice_at(3));
    } else if (is_sample_lz_o) {   // vaddr order for _o: [packed offset, u, v, slice]
        b.image_sample_lz_offset_2d(res->binding, operand_spatial(vread(cvg(1)), res->width),
                                    operand_spatial(vread(cvg(2)), res->height), vread(cvg(0)), out,
                                    slice_at(3));
    } else if (is_sample_l_o) {   // vaddr order: [packed offset, u, v, level]
        b.image_sample_lod_offset_2d(res->binding, operand_spatial(vread(cvg(1)), res->width),
                                     operand_spatial(vread(cvg(2)), res->height), vread(cvg(3)),
                                     gather_lod_terms(*res), vread(cvg(0)), out);
    } else if (is_sample_d) {   // vaddr order for _d: [Ds/Dx, Dt/Dx, Ds/Dy, Dt/Dy, u, v, slice]
        b.image_sample_grad_2d(
            res->binding, operand_spatial(vread(cvg(4)), res->width),
            operand_spatial(vread(cvg(5)), res->height), operand_spatial(vread(cvg(0)), res->width),
            operand_spatial(vread(cvg(1)), res->height), operand_spatial(vread(cvg(2)), res->width),
            operand_spatial(vread(cvg(3)), res->height), out, slice_at(6));
    } else {
        const auto coords2 = ir::lower_image_coordinates(
            b, ok,
            {2,
             in.mimg_a16 ? ir::ImageCoordinateForm::Packed16 : ir::ImageCoordinateForm::Separate,
             !is_load && normalize_sampler_coordinates,
             {res->width, res->height, 0u}},
            [&](uint32_t k) { return vread(cvg(k)); });
        const uint32_t cu = coords2[0], cv = coords2[1];
        if (is_sample)
            b.image_sample_2d(res->binding, cu, cv, out);
        else if (is_sample_lz)
            b.image_sample_lod_2d(res->binding, cu, cv, b.uconst(0), out);   // LOD 0
        // Explicit-LOD plain 2D uses [u,v,lod]. Graphics keeps the established
        // base-slice view for DIM=5, whose address is [u,v,slice,lod].
        else if (is_sample_l)
            b.image_sample_lod_2d(res->binding, cu, cv,
                                  vread(cvg(in.mimg_dim == 5u && res->img_dim == 5u ? 3u : 2u)),
                                  out);
        else if (dynamic_mip_load && materialized_mip_levels > 1u) {
            // See build_image_mip_clamp for the preserved value contract.
            // The register the shape predicate itself identified, not a second
            // derivation of it: for this packet family they are the same VGPR, and
            // reading it from one place keeps them that way.
            const uint32_t requested = vread(static_cast<int>(dynamic_mip_vgpr));
            const uint32_t lod = ir::lower_image_mip_clamp(b, requested, materialized_mip_levels);
            if (b.is_compute && !b.ngg_workgroup_shell)
                b.image_fetch_2d_lod(res->binding, cu, cv, lod, out);
            else
                b.image_fetch_2d_held_lod(res->binding, cu, cv, lod, out);
        } else
            b.image_fetch_2d(res->binding, cu, cv, out);
    }
    return std::nullopt;
}

}   // namespace prosper::gpu::ir
