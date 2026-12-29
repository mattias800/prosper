// image_case_routes.cpp — MIMG descriptor resolution and the size query (image_case_routes.hpp).
#include "gpu/recompiler/ir/lower/image_case_routes.hpp"

#include "gpu/recompiler/ir/lower/bvh_case_routes.hpp"
#include "gpu/recompiler/ir/lower/descriptor_provenance.hpp"
#include "gpu/recompiler/ir/lower/image_d16_lowering.hpp"
#include "gpu/recompiler/ir/lower/image_resolution_routes.hpp"
#include "gpu/recompiler/ir/lower/image_sampler_words.hpp"
#include "gpu/recompiler/ir/lower/image_storage_routes.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_unresolved_operand.hpp"
#include "gpu/resources/cube_sampling.hpp"

namespace prosper::gpu::ir {

uint32_t ImageCaseRoutes::vread(int r) {
    if (r == kOneRowGradient) return b.uconst(0);
    if (r == kOneRowY)
        return b.uconst(rdna2_mimg_sample_opcode(in.opcode) < 0x20u ? 0u : fbits(0.5f));
    return read_mimg_source_for_arbitrary_retry(b, rs, one_row ? *one_row : in, r, ok);
}

int ImageCaseRoutes::cvg(uint32_t k) {
    if (!one_row) return mimg_address_vgpr(rs, in, k);
    const int slot = one_row_guest_slot(in.opcode, k);
    return slot < 0 ? slot : mimg_address_vgpr(rs, *one_row, static_cast<uint32_t>(slot));
}

bool ImageCaseRoutes::write_mimg_results(const uint32_t out[4]) {
    const int vd = in.dst.value;
    if (!in.mimg_d16) {
        int written = 0;
        for (uint32_t component = 0; component < 4; ++component) {
            if (!(in.mimg_dmask & (1u << component))) continue;
            const uint32_t old = vreg_old(b, rs, vd + written);
            rs.vreg[vd + written] = out[component];
            predicate_write(b, rs, vd + written, old);
            ++written;
        }
        return true;
    }
    // An unsigned integer comes back in 16 bits. CONFIDENCE: MED -- that a 32-bit texel saturates;
    // no published text at hand says it, and only values above 65535 tell it from a truncation.
    // Unreal Engine 5 loads a 1x1 R32_UINT placeholder this way.
    const bool integer = uint_texture;
    if (!d16_float_resource && !integer) return false;
    std::array<uint32_t, 4> halves{out[0], out[1], out[2], out[3]};
    if (integer && res->format == DataFormat::Uint32)
        for (uint32_t component = 0; component < 4; ++component)
            if (in.mimg_dmask & (1u << component))
                halves[component] = b.uext2(Glsl_UMin, out[component], b.uconst(0xffffu));

    int word_index = 0;
    auto write_packed = [&](uint32_t value) {
        const uint32_t old = vreg_old(b, rs, vd + word_index);
        rs.vreg[vd + word_index] = value;
        predicate_write(b, rs, vd + word_index, old);
        ++word_index;
    };
    ir::lower_image_d16_results(b, in, halves.data(), integer, write_packed);
    return true;
}

bool ImageCaseRoutes::lower() {
    // Image op. Needs the resource table for the binding, so gated on allow_smem + rt. Two paths,
    // selected by the resolved resource's class: a STORAGE image (image_load/image_store, no
    // sampler — compute copy/blit) or a sampled TEXTURE (image_sample* / image_load via a combined
    // image+sampler). Other opcodes / NSA / gradient / compare variants are rejected (deferred).
    if (!allow_smem || !rt) { return refuse_here(); }
    rs.native_image_result_publication = {};
    begin_mimg_source_proof(rs, in.pc);

    // IMAGE_BVH_INTERSECT_RAY (GFX10 opcode 0xe6) has an image encoding but consumes a
    // four-dword BVH descriptor and eleven NSA VGPR operands. Vulkan ray-query support is
    // not available on every backend/device Prosper supports, so lower the exact RTIP 1.1
    // contract used by Astro Bot to ordinary read-only SSBO loads and scalar ALU. The
    // front-half admits only TYPE=8, triangle-return-mode=1 descriptors; keeping
    // the instruction gate equally narrow makes every unverified variant fail visibly.
    if (auto routed = ir::BvhCaseRoutes{
            ir::LoweringContext{b, rs, in, ok, allow_wave}, rt, [this](int r) { return vread(r); },
            [this](int r) {
                Operand word = in.src[1];
                word.value = r;
                return operand_bits(b, rs, in, word, &ok);
            }}.route())
        return *routed;

    // Which resource class THIS operation can accept, decided before any lookup runs.
    // image_store plus EVERY integer image atomic. This was the THIRD copy of the 0x08/0x0f/0x11
    // triple -- the others are the storage-image classifier in gpu_executor.cpp and the emitter's
    // own is_atomic test -- and all three must agree for an image atomic to compile. They did
    // agree, on the wrong set: exactly the ops the emitter happened to support.
    //
    // The failure mode when they DISAGREE is the instructive part. Widening the classifier alone
    // made this gate reject harder: the resource correctly became a StorageImage, and the clause
    // below then read "0x17 is not a storage op, so it must want a Texture; it is not a Texture"
    // and discarded it. A half-applied fix was worse than none (#2275).
    //
    // Opcodes verified by assembling each with llvm-mc, positive control image_atomic_add ->
    // word0 0xf0440128, byte-identical to the dword decoded from the guest here.
    const bool storage_only_op = in.opcode == 0x08 || in.opcode == 0x09 || in.opcode == 0x0f ||
                                 (in.opcode >= 0x11 && in.opcode <= 0x1a && in.opcode != 0x13);
    const ImageResourceRequirement image_requirement =
        storage_only_op                            ? ImageResourceRequirement::StorageOnly
        : (in.opcode == 0x00 || in.opcode == 0x0e) ? ImageResourceRequirement::Either
                                                   : ImageResourceRequirement::SampledOnly;

    // Resolve the T#/U# via SRSRC (src[1]) provenance: s_load tag (indirect) else user-data SGPR.
    //
    // Every lookup is CLASS-FILTERED. It used to take the first hit at each key and then null it
    // out on class further down, which is not the same thing and cost this file two distinct
    // failures: (a) an image resource sharing a key with an earlier buffer-class resource could
    // never be found -- one live vertex stage carries a ConstantBuffer and two VertexBuffers all
    // at sgpr_base 8, so the collision is real, not hypothetical -- and (b) a wrong-class hit on
    // the SRT route left `res` non-null, which SUPPRESSED the `!res` guard on the SGPR fallback,
    // so a route that could have resolved was never tried. Filtering inside the lookup makes the
    // search continue past a wrong-class entry instead of stopping on it.
    //
    // The ACCEPTED SET is unchanged -- `image_resource_class_satisfies` is exactly the old
    // post-check, verified by enumerating all 256x5 (opcode, class) pairs: 258 accepted, zero
    // disagreements, with a deliberately mis-mapped 0x0e control showing the comparison can
    // detect one. So this can never bind a class the op cannot use.
    //
    // What it CAN change, and the first version of this comment wrongly denied: ROUTE
    // PRECEDENCE. Where the first entry at a `fetch_pc` is buffer-class and a later one at
    // the same pc is image-class, the old code took the buffer hit, failed the class test and
    // fell through to the SRT/SGPR routes; this one lets the pc route win. That is the
    // intended contract -- exact per-use provenance outranks a table key, because a sample
    // and a store may share one key while needing different Vulkan classes -- but it means
    // the outcome can be a DIFFERENT, still class-valid resource, not only a rejection turned
    // into a resolution.
    //
    // NO REACHABLE INSTANCE IS KNOWN, and the first version of this comment claimed one that
    // cannot exist: "reachability needs the BVH piggyback to land on a texture-publishing pc".
    // It cannot -- that piggyback keys a ConstantBuffer by an IMAGE_BVH_INTERSECT_RAY pc, and
    // opcode 0xe6 returns from its own block above, before this lookup ever runs. The sentence
    // arrived verbatim from a review comment, carrying a file:line, and was promoted into
    // shipped code without anyone opening the cited path -- the #2049 -> #2052 shape CLAUDE.md
    // records, repeated. State the precedence change, which is real and provable from the
    // diff; do not attach a reachability story to it that has not been traced. #3126/#1634.
    res = rt->image_by_fetch_pc(in.pc, image_requirement);
    const bool resolved_for_this_pc = res != nullptr;
    if (!res)
        if (const auto routed = chosen_texture(image_requirement)) return *routed;
    if (!res) {
        uint32_t srt_tag = 0;
        if (sreg_srt_range_tag(rs, in.src[1].value, 8, srt_tag))
            res = rt->image_by_srt_offset(srt_tag, image_requirement);
        if (!res && !sreg_range_written(rs, in.src[1].value, 8))
            res = rt->image_by_sgpr_base(in.src[1].value, image_requirement);
        // The SRSRC range reads as written when the shader STAGED a direct descriptor into
        // it with s_mov_b32, so the lookup above is skipped even though the bits are still
        // the driver's. Resolve through the copy to where those words actually live (#1773).
        if (int ud_origin = 0; !res && sreg_range_ud_alias(rs, in.src[1].value, 8, ud_origin))
            res = rt->image_by_sgpr_base(ud_origin, image_requirement);
    }
    if (auto routed =
            ir::ImageResolutionRoutes{ir::LoweringContext{b, rs, in, ok, allow_wave}, res, rt,
                                      image_requirement, storage_only_op, sreg_srt_range_tag,
                                      sreg_range_ud_alias, sreg_range_written}
                .route())
        return *routed;
    if (!res) { return refuse_here(); }
    if (res->heap_records && !choose_from_heap()) return refuse_here();
    return lower_resolved(resolved_for_this_pc);
}

bool ImageCaseRoutes::lower_resolved(bool for_this_pc) {
    if (!one_row && one_row_image_access(in, *res)) {
        Rdna2Inst planar = in;
        planar.mimg_dim = in.mimg_dim == kDim1d ? kDim2d : kDim2dArray;
        ImageCaseRoutes routes{{b, rs, planar, ok, allow_wave}, allow_smem, rt};
        routes.one_row = &in;
        routes.res = res;
        return routes.lower_resolved(for_this_pc);
    }
    // An entry found by its registers describes the sampler they held at launch, or the one a load
    // brought in whole. Only an entry for this pc speaks for words the program put there itself.
    // A pixel program that computes a word from the launch keeps its table sampler (#5616).
    uint32_t sampler_tag = 0;
    int sampler_origin = 0;
    if (!b.is_fragment && !for_this_pc && rdna2_instruction_effects(in).memory.image_sampler &&
        sreg_range_written(rs, in.src[2].value, 4) &&
        !sreg_srt_range_tag(rs, in.src[2].value, 4, sampler_tag) &&
        !sreg_range_ud_alias(rs, in.src[2].value, 4, sampler_origin)) {
        name_unresolved_operand(b, in.pc, "replaced-sampler-word");
        return refuse_here();
    }
    if (ir::samples_with_an_undefined_word(b, rs, in)) {
        name_unresolved_operand(b, in.pc, "missing-sampler-word");
        return refuse_here();
    }
    uint_texture = res->format == DataFormat::Uint8 || res->format == DataFormat::Uint16 ||
                   res->format == DataFormat::Uint32 || res->format == DataFormat::Uint2_10_10_10 ||
                   res->format == DataFormat::Uint10_11_11;
    // D16 packs two floating-point result components into each VDATA dword. The image
    // helpers expose normalized/float resources as ordinary f32 bits, so the back-half
    // must explicitly convert and pack those values rather than writing one f32 per VGPR.
    // Likewise an IMAGE_STORE D16 consumes consecutive packed halves, not four full-width
    // VGPRs. GTA V's FSR1 RCAS pass depends on both halves of this contract: its dmask-f
    // R11G11B10F load writes v[12:13], and its dmask-f RGBA8 stores read v[14:15].
    // Unsigned D16 loads and stores pack integers instead.
    d16_float_resource = res->format == DataFormat::Float32 || res->format == DataFormat::Float16 ||
                         res->format == DataFormat::Unorm16 || res->format == DataFormat::Snorm16 ||
                         res->format == DataFormat::Unorm8 || res->format == DataFormat::Snorm8 ||
                         res->format == DataFormat::Float10_11_11 ||
                         res->format == DataFormat::Unorm5_6_5 ||
                         res->format == DataFormat::Unorm2_10_10_10 ||
                         res->format == DataFormat::Snorm2_10_10_10;

    // --- Storage-image path: image_load (0x00), image_store[_mip] (0x08/0x09), and R32_UINT
    if (res->cls == ResourceClass::StorageImage) {
        return ir::ImageStorageRoutes{
            {b, rs, in, ok, allow_wave},
            res,
            uint_texture,
            d16_float_resource,
            SQ_DIM_2D,
            SQ_DIM_3D,
            SQ_DIM_2D_ARRAY,
            [this](int r) { return vread(r); },
            [this](const uint32_t* out) { return write_mimg_results(out); },
            one_row}
            .lower();
    }

    array_contract = sampled_array_contract(in, *res, b.is_compute);
    if (auto routed = resinfo()) return *routed;

    // IMAGE_GET_LOD (0x60): rdna2_emit_image_lod.cpp.
    if (in.opcode == 0x60) {
        ok = emit_image_get_lod(b, rs, in, *res, uint_texture);
        return true;
    }

    return sampled();
}

std::optional<bool> ImageCaseRoutes::resinfo() {
    // image_get_resinfo (0x0e): sampled-image dimensions at the integer LOD in VADDR. The
    // DOLL UE4 volume initializer uses dim:3D, dmask:xyz to bounds-check its 8x8x8 dispatch
    // before loading and writing the volume. Array/cube queries remain deferred with their
    // corresponding sampled-image representations.
    if (in.opcode == 0x0e) {
        uint32_t dim;
        // A query names no texel, so compilers ask a 1D size of any image, and one that is only asked
        // needs no pixels. A one-row image is bound as 2D for its other accesses.
        const bool planar_view = one_row_image_query(in, *res);
        if (planar_view)
            dim = Dim_2D;
        else if (in.mimg_dim == 0u)
            dim = Dim_1D;
        else if (in.mimg_dim == 1u)
            dim = Dim_2D;
        else if (in.mimg_dim == 2u)
            dim = Dim_3D;
        // #2790: 2D_ARRAY (dim 5) queries as SPIR-V Dim_2D with Arrayed set, which is the
        // representation #325 already uploads and declares for these resources -- and
        // `image_get_resinfo` already branches on `tex_is_arrayed(binding)` to ask for the
        // ivec3 form and report its third component as the layer COUNT, which is exactly
        // what GET_RESINFO's third result means for a 2D_ARRAY T#. The lowering was widened
        // for the array case and this dispatch is the site that still declined it -- the
        // same lag #2265 records for the atomic coverage predicate.
        //
        // The backend-specific sampled_array_contract selects ivec2 or ivec3. Graphics
        // fallback views retain layer count one; compute Float16/Float32 DIM5 queries
        // observe the full selected array, consistently with their gather declaration.
        else if (in.mimg_dim == 3u)
            dim = Dim_Cube;
        else if (in.mimg_dim == 5u)
            dim = Dim_2D;
        else { return refuse_here(); }
        if (res->cls != ResourceClass::Texture) { return refuse_here(); }
        const bool arrayed =
            array_contract.declared_arrayed ||
            (dim == Dim_Cube && reads_cube_image() && draw_samples_cube_array(*res));
        if (!b.declare_texture(res->binding, dim, uint_texture, arrayed)) { return refuse_here(); }
        uint32_t out[4];
        b.image_get_resinfo(res->binding, dim, vread(in.src[0].value), out);
        if (planar_view) out[1] = b.uconst(1);   // a 1D query has no height
        int vd = in.dst.value, w = 0;
        for (uint32_t c = 0; c < 4; c++)
            if (in.mimg_dmask & (1u << c)) {
                uint32_t old = vreg_old(b, rs, vd + w);
                rs.vreg[vd + w] = out[c];
                predicate_write(b, rs, vd + w, old);
                w++;
            }
        return true;
    }
    return std::nullopt;
}

}   // namespace prosper::gpu::ir
