// image_sampled_routes.cpp — which sampled-image forms are admitted (image_case_routes.hpp).
#include "gpu/resources/texture_heap.hpp"
#include "gpu/recompiler/ir/lower/image_case_routes.hpp"

#include "gpu/recompiler/compiler_choices.hpp"
#include "gpu/recompiler/rdna2_native_image_results.hpp"
#include "gpu/resources/mip_chain_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <utility>

namespace prosper::gpu::ir {

std::optional<bool> ImageCaseRoutes::classify_sampled_operation() {
    // --- Sampled-texture path: image_sample* (0x20/0x24/0x25/0x27) / image_gather4_lz (0x47) /
    // image_gather4 (0x40, admitted only where LOD 0 is exact -- see the gather arm) /
    // image_load (0x00). 2D (any LOD variant) or 3D (implicit-LOD or LOD-0 sample); NSA allowed
    // (coords gathered below). image_sample = 0x20 (implicit-LOD), image_sample_l = 0x24
    // (explicit LOD in last coord), image_sample_b = 0x25 (implicit-LOD + BIAS in FIRST vaddr),
    // image_sample_lz = 0x27 (LOD 0), image_gather4_lz = 0x47 (2x2 single-channel gather,
    // base level), image_load = 0x00 (integer texel fetch). Opcodes round-trip-verified
    // via llvm-mc gfx1010 (#273).
    // op 0xa0 = the high-bit sibling of IMAGE_SAMPLE (0x20): the decoder builds the 8-bit
    // MIMG opcode as ((word0&1)<<7)|bits[24:18], so 0xa0 = 0x80|0x20. GTA V's (PPSA04263,
    // RAGE) intro/composite pipeline (es=0x2042d6a200 / ps=0x2042d83c00) issues it as a plain
    // 2D texture sample; rejecting it dropped that pipeline's draws and blacked the whole
    // frame (#1140). Lowered as an ordinary implicit-LOD sample it renders the animated
    // Rockstar Games intro logo correctly (live PPSA04263 capture). CONFIDENCE: MED — the base
    // op and the "samples a 2D texture" behavior are live-title evidence; the exact high-bit
    // family (an RDNA2 gfx10.3 sample variant) is not yet llvm-mc round-trip-verified, so a
    // future title exercising its distinguishing modifier may need a dedicated lowering.
    is_sample = (in.opcode == 0x20) || (in.opcode == 0xa0);
    is_zero_mip_load = in.opcode == 0x01;
    is_load = in.opcode == 0x00 || is_zero_mip_load;
    is_sample_l = (in.opcode == 0x24);
    is_sample_lz = (in.opcode == 0x27);
    is_sample_b = rdna2_mimg_sample_opcode(in.opcode) == 0x25;
    is_gather_lz = (in.opcode == 0x47);
    // image_gather4 = 0x40: gather with implicit LOD. Core SPIR-V OpImageGather only samples
    // base level (LOD 0, identical to _lz). This lowering is exact when the resource has only
    // one mip level (res->declared_mip_levels == 1u, CONFIDENCE: HIGH). In compute shaders,
    // prosper resolves implicit LOD to base level (CONFIDENCE: MED). Multi-level textures
    // in fragment shaders are refused fail-visibly to prevent shimmering/aliasing.
    is_gather = (in.opcode == 0x40);
    // image_gather4_c = 0x48, _o = 0x50 and _c_o = 0x58 add a comparison and an offset to it, and are
    // subject to the same condition. Ninja Gaiden 4 filters its shadow maps with the last one.
    is_implicit_gather = is_gather || in.opcode == 0x48 || in.opcode == 0x50 || in.opcode == 0x58;
    // image_gather4_l = 0x44: gather at an explicit level, the last address word. Seen on Unreal
    // Engine 5's depth-pyramid occlusion tests (Dawnwalker), whose shadow maps have an array of
    // pyramids: there the layer stands before the level. Compute only.
    is_gather_l = in.opcode == kMimgOpcodeGather4L && b.is_compute &&
                  (in.mimg_dim == 1u || in.mimg_dim == 5u);
    // image_sample_l_o = 0x34: PGA Tour 2K25 traces edges through a depth pyramid with it.
    is_sample_l_o = in.opcode == kMimgOpcodeSampleLO && b.is_compute && in.mimg_dim == 1u;
    is_sample_c_lz = (in.opcode == 0x2f);
    // image_gather4_lz_o = 0x57 (gather at base level with the _o packed-offset operand in the
    // FIRST vaddr — llvm-mc gfx1030 round-trip on live DOLL bytes: 0xf15c0808 "image_gather4_lz_o
    // v[4:7], [v0, v18, v19], ..." — coords follow the offset, matching image_sample_b's
    // modifier-first vaddr convention). DOLL's FXAA/upsample pass PS (#294).
    is_gather_lz_o = rdna2_mimg_gather_form(in.opcode) == 0x57;
    // image_gather4_c_lz = 0x4f and image_gather4_c_lz_o = 0x5f: four depth comparisons, one per
    // texel of the footprint. The reference follows the offset and precedes the coordinates (ISA
    // 8.2.5). Demon's Souls filters its cascaded shadow maps with the offset form.
    is_gather_c_lz = rdna2_mimg_gather_form(in.opcode) == 0x4f;
    is_gather_c_lz_o = rdna2_mimg_gather_form(in.opcode) == 0x5f;
    // image_sample_lz_o = 0x37 (LOD-0 sample with the _o packed-offset FIRST vaddr — llvm-mc
    // gfx1010 round-trip on live DOLL FXAA bytes: 0xf0dc0808/0xf0dc080a "image_sample_lz_o";
    // the offset-adjust folds into the normalized coords, see image_sample_lz_offset_2d).
    is_sample_lz_o = (in.opcode == 0x37);
    // image_sample_d = 0x22: sample with EXPLICIT gradients. For 2D the vaddr packs four
    // derivative dwords FIRST — [Ds/Dx, Dt/Dx, Ds/Dy, Dt/Dy] — then the (u,v) coords, per ISA
    // 8.2.4's "{derivative}{body}" order. Blue Prince (PPSA25009) issues it as a plain 2D texture
    // sample in a fragment shader (ps=0x2011d60100); rejecting it dropped that whole pipeline's
    // draws. Preserve those explicit derivatives with OpImageSampleExplicitLod + Grad: projected,
    // wrapped, atlas, and uniform coordinates do not share the screen quad's implicit derivative.
    // CONFIDENCE: HIGH — operand order is ISA-defined and an execution regression distinguishes the
    // requested gradient-selected mip from the implicit-derivative result.
    //
    // image_sample_cd = 0x68 takes the same operands in the same order (llvm-mc gfx1030:
    // 0xf1a00f08 "image_sample_cd v[6:9], v[0:5], ..." beside 0xf0880f08 "image_sample_d"),
    // contiguous and NSA, so it takes the same Grad lowering. Only this opcode: the siblings
    // 0x69-0x6f (_cd_cl, _c_cd, _c_cd_cl, _cd_o, _cd_cl_o, _c_cd_o, _c_cd_cl_o) add a clamp,
    // a dref or a packed offset to the address, so the exact-opcode test below keeps them
    // refused. The Pathless (PPSA01826, six fragment programs), Little Nightmares II
    // (PPSA02154) and Sonic Origins (PPSA05325, NSA) issue it as a plain 2D sample; with no
    // lowering every one of those draws was dropped (#4808).
    // The lowering is stage-agnostic, like _d's: explicit Grad needs no quad, so compute and
    // vertex programs issuing 0x68 are admitted too. Only fragment use is seen or tested.
    // CONFIDENCE: MED -- the "C" (coarse) form selects one LOD per 2x2 quad from the supplied
    // derivatives; Grad evaluates it per invocation. They agree when the derivatives are
    // quad-uniform (what ddx_coarse supplies; not checked against any title here), and a
    // quad whose lanes differ may get a neighbouring mip per pixel. How the hardware reduces
    // a quad to one LOD (lane 0, an average) is not established. Only quad-uniform is tested.
    is_sample_d = (in.opcode == 0x22) || (in.opcode == 0x68);
    // image_sample_c (0x28) / image_sample_o (0x30) on a one-level 2D texture (#4808):
    // mimg_single_level_implicit_form in rdna2_alu_support.hpp has the contract.
    is_sample_c = in.opcode == 0x28 && mimg_single_level_implicit_form(in, *res);
    is_sample_o =
        rdna2_mimg_sample_opcode(in.opcode) == 0x30 && mimg_single_level_implicit_form(in, *res);
    // Float32 graphics arrays admit only the forms that a test covers for that representation. Every
    // other format takes all forms, and each passes the guest's layer on.
    if (array_contract.graphics_declared_array && res->format == DataFormat::Float32 &&
        in.mimg_dim == 5u &&
        (in.mimg_a16 || (!is_load && !is_sample && !is_sample_l && !is_sample_lz &&
                         !is_sample_c_lz && !is_gather_lz && !is_gather && !is_gather_lz_o &&
                         !is_gather_c_lz && !is_gather_c_lz_o))) {
        return refuse_here();
    }
    // Only full-width coordinates and results are admitted here. Cache/status and
    // reserved controls cannot be admitted by widening the array opcode list alone.
    if (array_contract.float_array_gather &&
        (in.mimg_a16 || in.mimg_d16 || in.mimg_r128 || in.mimg_tfe || in.mimg_lwe || in.mimg_dlc ||
         in.mimg_glc || in.mimg_slc || in.mimg_reserved || in.has_modifier)) {
        return refuse_here();
    }
    // #325: supported 2D_ARRAY resources can be uploaded as arrays. BC graphics
    // declarations remain resource-wide; an ordinary instruction on one reads layer 0.
    // Layered Float32 graphics resources can instead expose a 2D base-slice view when
    // every consumer of the binding declares it that way.
    const bool dim2d = (in.mimg_dim == 1u || in.mimg_dim == 5u);
    dim3d = (in.mimg_dim == 2u);
    // An image of one sample per pixel is bound as a plain one (image_descriptor_dim), and the sample
    // coordinate behind x and y can only name that sample. Hi-Fi Rush copies depth this way.
    single_sample_fetch = in.mimg_dim == 6u && is_load && res->img_dim == 1u &&
                          res->sample_count == 1u && msaa_address_form();
    dim_msaa = in.mimg_dim == 6u && !single_sample_fetch;
    dimcube = (in.mimg_dim == 3u);   // CUBE: stacked-face 2D lowering (#273, below)
    // NOLINTNEXTLINE(concurrency-mt-unsafe): existing diagnostic read, moved with its case.
    if (in.mimg_dim == 5u && getenv("PROSPER_GFXLOG"))
        fprintf(stderr, "[recompile] 2D_ARRAY image op: resource %s an uploaded array (#325)\n",
                array_contract.resource_arrayed ? "IS" : "is NOT");
    if ((!is_sample && !is_load && !is_sample_l && !is_sample_lz && !is_sample_b &&
         !is_sample_c_lz && !is_gather_lz && !is_gather && !is_gather_l && !is_gather_lz_o &&
         !is_gather_c_lz && !is_gather_c_lz_o && !is_sample_lz_o && !is_sample_d && !is_sample_c &&
         !is_sample_o && !is_sample_l_o) ||
        (!dim2d && !dim3d && !dimcube && !dim_msaa && !single_sample_fetch)) {
        return refuse_here();
    }
    if (res->cls != ResourceClass::Texture) { return refuse_here(); }
    return std::nullopt;
}

std::optional<bool> ImageCaseRoutes::resolve_mip_operand() {
    // #3048: the guest's mip selector no longer has to be discarded. When the compute
    // backend materializes this resource's whole declared chain -- one derivation,
    // `shader_resource_compute_mip_chain_levels`, read by BOTH this lowering and
    // live_compute's image creation so the two cannot disagree about how many levels exist
    // -- the operand reaches OpImageFetch's Lod.
    //
    // That agreement is about the COUNT ONLY, and reading it as more is a documented
    // mistake (#2818): live_compute applies a SECOND, independent SHAPE test that this
    // lowering never consults -- `compute_binding_mip_chain_materializable` and the realized
    // binding's own terms -- so a resource admitted here can still have its dispatch
    // dropped downstream at `[compute-mip-chain]`. A non-zero level count from this
    // function is NOT a promise that the backend will build the chain.
    // This is the only honest answer for the
    // dynamic case: Sonic Frontiers' three scene-width stage kernels issue IMAGE_LOAD_MIP
    // against a 12-level 2048x2048 R32G32_FLOAT surface with the mip NOT provably zero, so
    // the specialization below can never admit them.
    //
    // A draw's image may hold fewer levels than the plan counts: the renderer's own first levels, or
    // the base level alone. Its lowering asks the image (image_fetch_2d_held_lod), so the declared
    // count is enough there: the plan knows no block-compressed chain, which a draw does upload.
    materialized_mip_levels = prosper::gpu::shader_resource_compute_mip_chain_levels(*res);
    if (is_zero_mip_load && (!b.is_compute || b.ngg_workgroup_shell))
        materialized_mip_levels = std::max(materialized_mip_levels, res->declared_mip_levels);
    // The lowering asks the image that the element names for its levels.
    if (is_zero_mip_load && res->heap_records) materialized_mip_levels = kMaxTextureHeapLevels;
    if (b.is_compute && (is_sample_l || is_gather_l || is_sample_l_o) &&
        res->declared_mip_levels > 1u && materialized_mip_levels == 1u) {
        // The module is right, but the image it samples has only its base level, so every other
        // level reads the wrong texels. Say so once per program and instruction.
        static std::mutex mutex;
        static std::set<std::pair<uint64_t, uint32_t>> reported;
        const std::lock_guard<std::mutex> lock(mutex);
        if (reported.emplace(b.diagnostic.program_address, in.pc).second)
            std::fprintf(stderr,
                         "[mimg-lod] program=0x%llx pc=%u samples an explicit level of a texture "
                         "that declares %u levels but uploads only the base one: addr=0x%llx "
                         "%ux%u dataformat=%d ncomp=%u tile=%u\n",
                         (unsigned long long)b.diagnostic.program_address, in.pc,
                         res->declared_mip_levels, (unsigned long long)res->gpu_addr, res->width,
                         res->height, (int)res->format, res->num_components, res->tile_mode);
    }
    // A texture that declares one level has no other to choose: every requested level clamps to it
    // (Silent Hill 2's 1x1 placeholder textures).
    const bool only_level = res->declared_mip_levels == 1u && !res->in_mip_tail;
    // Compute binds an array with every layer's chain, and its address names the layer.
    const bool compute_array = b.is_compute && !b.ngg_workgroup_shell && in.mimg_dim == 5u &&
                               res->img_dim == 5u && res->depth > 1u;
    dynamic_mip_load =
        is_zero_mip_load && (materialized_mip_levels > 1u || only_level) &&
        rdna2_mimg_dynamic_mip_shape(in, &dynamic_mip_vgpr) &&
        (compute_array || (in.mimg_dim == 2u && res->img_dim == 2u && !res->in_mip_tail) ||
         (in.mimg_dim == SQ_DIM_2D &&
          prosper::gpu::shader_resource_uses_ordinary_2d_image(*res, true, false, false))) &&
        // `res->unnormalized` used to be refused here. It is NOT a property of this
        // operation (#2818). FORCE_UNNORMALIZED is S# WORD0[15] -- a SAMPLER bit that
        // decides how a sample's coordinates are interpreted -- and `IMAGE_LOAD_MIP`
        // binds no sampler at all: it addresses texels by integer coordinate, so there
        // are no normalized coordinates for the bit to describe. The zero-mip
        // specialization immediately below never consulted it, so the two IMAGE_LOAD_MIP
        // routes disagreed about whether a sampler flag gates a load; this is the half
        // that was wrong.
        //
        // Measured: Sonic Frontiers' three scene-width Cyber Space kernels declined with
        // `ord2d=1 res_unnorm=1 depth_cmp=0 dim_is_2d=1 dyn_shape=1 materialized_mips=12`
        // -- every other term of THIS gate satisfied, the chain PLAN resolving twelve
        // levels, and this one sampler bit holding the lowering. CONFIDENCE: HIGH -- the
        // operand is an integer texel coordinate by ISA definition, and the accepting
        // sibling path already ignores the bit.
        //
        // `materialized_mips` is a PLAN count, NOT "the backend built the chain" -- see
        // the note on `shader_resource_compute_mip_chain_levels` above. For this title's
        // 2D_ARRAY resource the dispatch is still declined downstream; admitting it here
        // moves the reject, it does not open the path.
        //
        // `depth_compare` is NOT removed alongside it. It is equally meaningless for a
        // load, but it is only ever set for IMAGE_SAMPLE_C* (see its declaration), so no
        // measured resource reaches here with it set and widening it would be an
        // unexercised change. Note the standalone `!res->depth_compare` below is
        // redundant belt-and-braces: `shader_resource_uses_ordinary_2d_image` already
        // tests it (shader_resources.hpp). Kept deliberately so this gate reads as a
        // complete statement of its own terms rather than depending on a helper's
        // internals.
        //
        // `in_mip_tail` used to be refused here as well. It no longer is (#3134): a
        // tail-packed selected level is a MODELLED placement, and the level count above is
        // the authority on it -- `shader_resource_mip_chain_plan` admits the tail only
        // after proving its own in-block coordinates equal the ones the descriptor decode
        // published, and reports one level otherwise. Repeating the test here would have
        // kept refusing the whole small-texture class (Stray's 32x32 six-level pyramid is
        // smaller than one 64 KiB macroblock, so EVERY one of its levels is in the tail)
        // for a placement the backend now uploads.
        !res->depth_compare && res->sample_count == 1u &&
        // The compute backend decides itself about a compressed source, whatever level is read.
        (!res->compression_enabled || (only_level && b.is_compute && !b.ngg_workgroup_shell));
    if (dynamic_mip_load && !only_level && (!b.is_compute || b.ngg_workgroup_shell)) {
        static std::mutex draw_mutex;
        static std::set<std::pair<uint64_t, uint32_t>> draw_reported;
        const std::scoped_lock lock(draw_mutex);
        if (draw_reported.emplace(b.diagnostic.program_address, in.pc).second)
            std::fprintf(
                stderr,
                "[mimg-mip] program=0x%llx pc=%u reads a run-time level of a %u-level "
                "texture in a draw: addr=0x%llx %ux%u dataformat=%d ncomp=%u. A level "
                "that the renderer did not draw and that is not uploaded (only integer and "
                "block-compressed ones are) comes from the level above it\n",
                (unsigned long long)b.diagnostic.program_address, in.pc, materialized_mip_levels,
                (unsigned long long)res->gpu_addr, res->width, res->height, (int)res->format,
                res->num_components);
    }
    // IMAGE_LOAD_MIP's final address is a real guest mip selector. Specialize it away only
    // after the per-use fold and the materialized-resource checks agree. The 2D_ARRAY form
    // retains its slice coordinate; only the separately proven mip operand is discarded.
    // Compression is not a question about the mip: the compute backend refuses a compressed
    // source it has no pixels for (GTA V reads its own depth buffer this way). The graphics
    // backend has no such refusal, so a compressed image stays refused there.
    if (is_zero_mip_load && !dynamic_mip_load &&
        (!rdna2_mimg_zero_mip_shape(in) || !res->proven_zero_mip || res->img_dim != in.mimg_dim ||
         res->sample_count != 1u || res->declared_mip_levels != 1u || res->in_mip_tail ||
         (!b.is_compute && (res->compression_enabled || in.mimg_dim == 5u)))) {
        // Name the sub-condition. Seven terms collapse into one
        // `mode=unresolved-operand`, and an investigation cannot act on that: "the mip is
        // not proven zero" and "the resource declares compression" are different pieces of
        // work. Ungated and deduped per pc, so it costs one line per declining site --
        // PROSPER_DBG, the usual home for this, produces a ~1.5 GB log and desyncs the pad
        // script badly enough that the route never reaches the phase being diagnosed.
        static std::mutex mip_mutex;
        // Same program-scoped key as [mimg-mip-why]; see the note there.
        static std::set<std::pair<uint64_t, uint32_t>> mip_reported;
        bool first_mip = false;
        {
            std::lock_guard<std::mutex> lock(mip_mutex);
            first_mip = mip_reported.emplace(b.diagnostic.program_address, in.pc).second;
        }
        if (first_mip)
            std::fprintf(
                stderr,
                "[mimg-mip] program=0x%llx image_load_mip declined pc=%u shape=%d "
                "proven_zero_mip=%d img_dim=%u/%u samples=%u mips=%u mip_tail=%d "
                "compressed=%d array_in_gfx=%d addr=0x%llx %ux%ux%u "
                "dataformat=%d ncomp=%u "
                "tile=%u dmask=0x%x unorm=%u glc=%u layer_stride=%u "
                "dyn_shape=%d nsa=%u materialized_mips=%u compute=%d "
                "ord2d=%d res_unnorm=%u depth_cmp=%u dim_is_2d=%d\n",
                (unsigned long long)b.diagnostic.program_address, in.pc,
                (int)rdna2_mimg_zero_mip_shape(in), (int)res->proven_zero_mip, res->img_dim,
                in.mimg_dim, res->sample_count, res->declared_mip_levels, (int)res->in_mip_tail,
                (int)res->compression_enabled, (int)(in.mimg_dim == 5u && !b.is_compute),
                (unsigned long long)res->gpu_addr, res->width, res->height, res->depth,
                (int)res->format, res->num_components, res->tile_mode, in.mimg_dmask,
                (unsigned)in.mimg_unorm, (unsigned)in.mimg_glc, res->layer_stride_bytes,
                // The DYNAMIC route's own inputs. Without these the line names
                // only the zero-mip specialization's terms, and an investigation
                // reading it cannot tell "the address encoding is not modelled"
                // (#3134's original state) from "the chain is not materialized on
                // this stage" -- which are different pieces of work.
                (int)rdna2_mimg_dynamic_mip_shape(in), in.mimg_nsa, materialized_mip_levels,
                (int)b.is_compute,
                // The remaining terms of the DYNAMIC gate. Without these the line
                // reports `dyn_shape=1 materialized_mips=12 compute=1` -- every
                // headline precondition satisfied -- and still says "declined",
                // which names no work. `res_unnorm` and `depth_cmp` are the
                // RESOURCE's own fields; the `unorm=` field above is the
                // INSTRUCTION's `mimg_unorm` and is a different thing.
                (int)prosper::gpu::shader_resource_uses_ordinary_2d_image(*res, true, false, false),
                res->unnormalized, (unsigned)res->depth_compare, (int)(in.mimg_dim == SQ_DIM_2D));
        return refuse_here();
    }
    return std::nullopt;
}

// x, y, sample in consecutive registers or in the one extra word of the short NSA form.
bool ImageCaseRoutes::msaa_address_form() const {
    return !in.mimg_unorm && !in.has_modifier &&
           (in.len_dwords == 2u || (in.len_dwords == 3u && (in.words[2] & 0xffff0000u) == 0u));
}

std::optional<bool> ImageCaseRoutes::admit_address_form() {
    // Guest 2D_MSAA IMAGE_LOAD is represented exactly as a host single-sample 2D array: the
    // guest sample coordinate selects the array layer. Asterix's resolve PS mixes the ordinary
    // consecutive-vaddr packet with three one-extra-dword NSA packets; llvm-mc gfx1030 confirms
    // those NSA addresses are [x,y,sample] in bytes {VADDR, words[2].lo, words[2].byte1}.
    // Accept only those two exact address shapes. Nonzero unused NSA bytes could carry further
    // operands, and every other MSAA op/count/address shape stays fail-visible.
    msaa_array_fetch = dim_msaa && is_load && msaa_address_form() && res->img_dim == 6u &&
                       res->sample_count == 4u && res->depth == 1u &&
                       res->declared_mip_levels == 1u && !res->depth_compare;
    if (dim_msaa && !msaa_array_fetch) { return refuse_here(); }
    // S# FORCE_UNNORMALIZED makes only the spatial sample coordinates texel-space. Vulkan's
    // native unnormalized sampler cannot represent the guest contract in general (R-Type's
    // live S# combines it with wrap addressing and a nonzero max LOD), so retain the ordinary
    // sampler and convert texels to normalized coordinates in the shader. Array layers, cube
    // faces, explicit LOD/bias, DREF and packed offsets are not spatial coordinates. Explicit
    // gradients receive the same per-axis scale so mip selection remains identical.
    normalize_sampler_coordinates =
        res->unnormalized && compiler_choice(CompilerChoice::NormalizeSamplerCoordinates) != 0;
    // UNRM=1 supplies unnormalized (texel-space) coordinates (Table 100). Compilers set it
    // only on loads/stores/atomics — and our fetch paths are already texel-space — but a
    // SAMPLER op with UNRM set would treat texel coords as normalized and sample a wildly
    // wrong location. Reject the sampler forms until a live title exercises one.
    if (in.mimg_unorm && !is_load) { return refuse_here(); }
    // coords (normalized float for sample, integer texel for load). Non-NSA: consecutive from VADDR.
    // NSA (len>2): coord0 = VADDR, coord k>=1 = byte (k-1) of the extra address dwords words[2..3].
    // GTA V's FSR1 RCAS packet uses ordinary 2D IMAGE_LOAD with A16: unsigned x/y
    // texel coordinates occupy the low/high 16-bit halves of ONE VADDR VGPR (LLVM prints
    // `image_load ..., v0, ... a16 d16`, not `v[0:1]`). Sample-family A16 carries fp16
    // addresses, and array/MSAA have different operand shapes; retain only the exact
    // integer-load contract until those forms have independent evidence. The address has the shape
    // the instruction says: a 2D load of an arrayed image gives x and y, and reads its first slice.
    // A 3D load has z, and one of an array its slice, in the low half of the next address word (ISA
    // 70648 8.2.4: two components a word), which NSA names on its own.
    const bool planar =
        in.mimg_dim == SQ_DIM_2D && (res->img_dim == SQ_DIM_2D || res->img_dim == 5u);
    const bool volume = in.mimg_dim == 2u && res->img_dim == 2u;
    // As with separate addresses, a texture of one layer has every layer the instruction may name.
    const bool array = in.mimg_dim == 5u && (res->img_dim == 5u || res->img_dim == SQ_DIM_2D);
    if (in.mimg_a16 && (in.opcode != 0x00 || (!planar && !volume && !array) || one_row)) {
        return refuse_here();
    }
    return std::nullopt;
}

bool ImageCaseRoutes::sampled() {
    if (auto routed = classify_sampled_operation()) return *routed;
    if (auto routed = resolve_mip_operand()) return *routed;
    if (auto routed = admit_address_form()) return *routed;
    uint32_t out[4];
    const auto routed = dimcube                           ? sample_cube(out)
                        : dim3d                           ? sample_volume(out)
                        : (is_sample_c_lz || is_sample_c) ? sample_compare(out)
                        : (is_gather_lz || is_gather || is_gather_l || is_gather_lz_o ||
                           is_gather_c_lz || is_gather_c_lz_o)
                            ? gather(out)
                            : sample_planar(out);
    if (routed) return *routed;
    // D16 changes the VDATA layout, not the logical image result: selected components are
    // still in dmask order, but two binary16 values share each consecutive VGPR.
    if (!write_mimg_results(out)) { return refuse_here(); }
    record_native_image_result(rs, in);
    return true;
}

}   // namespace prosper::gpu::ir
