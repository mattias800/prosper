// Pure textual relocation by tools/refactor/extract_case_routes.py; no new image semantics.
#include "gpu/recompiler/ir/ops/vector_subword.hpp"
#include "gpu/recompiler/ir/lower/image_one_row.hpp"
#include "gpu/recompiler/ir/lower/image_storage_routes.hpp"
#include "gpu/recompiler/ir/lower/image_store_values_lowering.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_mimg_store.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/recompiler/storage_dst_sel.hpp"
#include "gpu/recompiler/ir/ops/image_linear_index.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <cstdint>
#include <cstdlib>
namespace prosper::gpu::ir {
// NOLINTBEGIN(concurrency-mt-unsafe): the existing cached diagnostic choice retains its timing.
bool ImageStorageRoutes::lower() {
    const bool is_ld = in.opcode == 0x00;
    const bool is_mip_st = in.opcode == 0x09;
    const bool is_st = in.opcode == 0x08 || is_mip_st;
    // IMAGE_STORE_MIP is an IMAGE_STORE to the level its last address names. The front half proves
    // that level constant at this use and publishes the resource as that one level, which is what
    // proven_zero_mip says here; without the proof the level cannot be dropped.
    if (is_mip_st &&
        (!rdna2_mimg_zero_mip_shape(in) || !res->proven_zero_mip || res->sample_count != 1u ||
         res->declared_mip_levels != 1u || (res->compression_enabled && !b.is_compute))) {
        return refuse_here();
    }
    // Opcodes verified with llvm-mc; add/positive-control matches the guest's own word0 (#2275).
    uint16_t spirv_atomic = 0;
    switch (in.opcode) {
        case 0x0f: spirv_atomic = Op_AtomicExchange; break;
        case kMimgOpcodeAtomicCmpSwap: spirv_atomic = Op_AtomicCompareExchange; break;
        case 0x11: spirv_atomic = Op_AtomicIAdd; break;
        case 0x12: spirv_atomic = Op_AtomicISub; break;
        case 0x14: spirv_atomic = Op_AtomicSMin; break;
        case 0x15: spirv_atomic = Op_AtomicUMin; break;
        case 0x16: spirv_atomic = Op_AtomicSMax; break;
        case 0x17: spirv_atomic = Op_AtomicUMax; break;
        case 0x18: spirv_atomic = Op_AtomicAnd; break;
        case 0x19: spirv_atomic = Op_AtomicOr; break;
        case 0x1a: spirv_atomic = Op_AtomicXor; break;
        default: break;
    }
    const bool is_atomic = spirv_atomic != 0;
    const bool compare_swap = spirv_atomic == Op_AtomicCompareExchange;
    if (!is_ld && !is_st && !is_atomic) { return refuse_here(); }
    uint32_t dim, ncoord;
    bool arrayed = false, ms = false;
    switch (
        in.mimg_dim) {   // SQ_RSRC dim -> SPIR-V Dim + coord count (+ array layer / MSAA sample)
        case 0:
            dim = Dim_1D;
            ncoord = 1;
            break;   // 1D
        case 1:
            dim = Dim_2D;
            ncoord = 2;
            break;   // 2D
        case 2:
            dim = Dim_3D;
            ncoord = 3;
            break;   // 3D
        case 4:
            dim = Dim_1D;
            ncoord = 2;
            arrayed = true;
            break;   // 1D_ARRAY (x, layer)
        case 5:
            dim = Dim_2D;
            ncoord = 3;
            arrayed = true;
            break;   // 2D_ARRAY (x, y, layer)
        case 6:
            dim = Dim_2D;
            ncoord = 2;
            ms = true;
            break;   // 2D_MSAA (x, y) + sample index
        case 7:
            dim = Dim_2D;
            ncoord = 3;
            arrayed = true;
            ms = true;
            break;   // 2D_MSAA_ARRAY (x,y,layer)+sample
        default: return refuse_here();   // cube storage images deferred
    }
    if (ms && (is_st || is_atomic)) { return refuse_here(); }
    const uint32_t components = res->num_components ? res->num_components : 1;
    // The live Astro Bot visibility image is an ordinary 2D R32_UINT surface. Keep the
    // first atomic implementation exact and fail-visible for every other image shape;
    // atomics require a typed integer image in Vulkan/SPIR-V rather than Format=Unknown.
    // 2D and 2D_ARRAY. The array layer was added for #2265: Sonic Racing: CrossWorlds
    // issues IMAGE_ATOMIC_ADD at dim=2D_ARRAY on a default launch, and the storage
    // load/store siblings had already been generalised over the layer while the atomic
    // had not. `res->depth` is the layer COUNT for an arrayed view, so it is required to
    // be exactly 1 only in the non-arrayed case.
    // A volume is indexed the same way, slice by slice.
    const bool atomic_layered = (in.mimg_dim == SQ_DIM_2D_ARRAY && arrayed && !ms) ||
                                (in.mimg_dim == SQ_DIM_3D && res->img_dim == 2u);
    // A load or store of an image that the program also counts in is an atomic one of the same buffer,
    // which orders them among each other.
    const bool beside_atomics = !is_atomic && !ms && (in.mimg_dim == SQ_DIM_2D || atomic_layered) &&
                                arrayed == (res->img_dim == SQ_DIM_2D_ARRAY) &&
                                b.images_beside_atomics.contains(res->binding);
    // #2265: the RESOURCE half is now shader_resource_supports_atomic_image_buffer,
    // shared with the descriptor validator and the backend materialization. Those three
    // had drifted -- #2272 widened this gate over the array layer and left the other
    // two on the single-layer clause, so this lowering emitted a StorageBuffer binding
    // that its own validator then rejected as WrongType and the dispatch was skipped
    // every frame. The INSTRUCTION half stays here, because only this site sees it.
    // A 64-bit texel is one operand: VDATA holds its low word and the next VGPR its high word. Unreal's
    // Nanite rasterizes into such an image with IMAGE_ATOMIC_UMAX, depth in the high word.
    const bool wide_atomic = is_atomic && shader_resource_atomic_texel_bytes(*res) == 8;
    // A draw does so only in the guest's own bytes, and only with 64-bit texels: an image of 32-bit ones
    // is copied home where the guest's memory cannot be bound, and is loaded and stored as well.
    const bool atomic_buffer =
        beside_atomics ||
        (is_atomic && (b.is_compute || (wide_atomic && b.draw_atomics_in_guest_memory &&
                                        atomic_image_guest_layout(*res).has_value())));
    if (is_atomic &&
        ((in.mimg_dim != SQ_DIM_2D && !atomic_layered) || ms || in.len_dwords < 2 ||
         in.mimg_unorm || in.mimg_d16 || in.mimg_dmask != (wide_atomic || compare_swap ? 3u : 1u) ||
         (wide_atomic && compare_swap) ||   // four words of data
         (wide_atomic && !(atomic_buffer && b.storage_buffer_int64_atomics)) ||
         arrayed != (res->img_dim == SQ_DIM_2D_ARRAY) ||
         (res->img_dim == SQ_DIM_3D) != (in.mimg_dim == SQ_DIM_3D) ||
         // Only the compute backend marks the metadata uncompressed afterwards.
         (res->compression_enabled && !b.is_compute) ||
         !shader_resource_supports_atomic_image_buffer(*res))) {
        log_recompile_diagnostic(
            b.diagnostic, "atomic-image-refused", "alu",
            "pc=%u instruction{dim=%u dmask=0x%x unorm=%d d16=%d len=%u} image{addr=0x%llx "
            "%ux%ux%u "
            "dim=%u class=%u fmt=%u comps=%u tile=%u compressed=%d mip-tail=%d depth=%d}",
            in.pc, in.mimg_dim, in.mimg_dmask, in.mimg_unorm, in.mimg_d16, in.len_dwords,
            static_cast<unsigned long long>(res->gpu_addr), res->width, res->height, res->depth,
            res->img_dim, static_cast<unsigned>(res->cls), static_cast<unsigned>(res->format),
            res->num_components, res->tile_mode, res->compression_enabled, res->in_mip_tail,
            res->depth_compare);
        return refuse_here();
    }
    // Same-binary control for the one-layer 2D descriptor / 2D_ARRAY instruction
    // extension. Sample once per process: changing the mode within a shader-cache
    // lifetime would otherwise reuse a module compiled under the other policy.
    static const bool single_layer_array_native_disabled =
        std::getenv("PROSPER_NO_NATIVE_SINGLE_LAYER_ARRAY_STORAGE") != nullptr;
    const bool single_layer_array_from_2d =
        dim == Dim_2D && arrayed && !ms && res->img_dim == 1 && res->depth == 1;
    const bool single_layer_array_native_allowed =
        !single_layer_array_from_2d || (b.is_compute && !single_layer_array_native_disabled);
    const bool native_2d_storage =
        shader_resource_uses_native_2d_storage_image(*res, dim == Dim_2D, arrayed, ms) &&
        single_layer_array_native_allowed &&
        (res->img_dim != 3u || b.is_compute);   // draws keep raw texels for a cube
    const bool ordinary_3d = in.mimg_dim == SQ_DIM_3D && res->img_dim == 2 && res->depth &&
                             !arrayed && !ms && !res->depth_compare;
    const uint32_t native_support_bit =
        ordinary_3d ? native_storage_3d_format_support_bit(res->format, components)
                    : native_storage_format_support_bit(res->format, components);
    // Vulkan permits B10G11R11 storage conversion, but RADV stores finite values with
    // a systematic downward bias while the guest conversion is round-to-nearest-even
    // (#1790). Keep the exact shader-side R32ui pack authoritative in ordinary/single-
    // layer-arrayed 2D and 3D, even when the device advertises native typed storage.
    // Other float formats retain the device-gated native path below.
    const bool packed_r11 = b.packed_r11_storage && (native_2d_storage || ordinary_3d) && !ms &&
                            !is_atomic && res->format == DataFormat::Float10_11_11 &&
                            components == 3;
    // The renderer holds the guest's own texels only for a plain 2D image (draw_storage_image.hpp).
    const bool native_float = !packed_r11 && (native_2d_storage || ordinary_3d) &&
                              (b.is_compute || (!arrayed && res->img_dim == 1)) &&
                              native_float_storage_image_supported(
                                  res->format, components, res->srgb,
                                  (b.native_storage_format_support & native_support_bit) != 0);
    const bool native_uint = !packed_r11 && !is_atomic &&
                             (native_2d_storage || (ordinary_3d && res->sample_count == 1)) &&
                             native_uint_storage_image_supported(
                                 res->format, components, res->srgb,
                                 (b.native_storage_format_support & native_support_bit) != 0);
    if (atomic_buffer) {
        if (!b.declare_atomic_image_buffer(res->binding)) { return refuse_here(); }
    } else {
        const bool native_r32ui = is_atomic;
        b.declare_storage_image(res->binding, dim, arrayed, ms, native_float,
                                (native_r32ui || packed_r11) ? ImgFmt_R32ui
                                : native_uint ? native_uint_spirv_format(res->format, components)
                                              : ImgFmt_Unknown,
                                packed_r11);
    }
    // Non-NSA coords follow VADDR; NSA coord0=VADDR, coord k>=1 is byte (k-1) of
    // words[2..3] (dword2=addr1..4, dword3=addr5..8), verified via llvm-mc gfx1010.
    // A16 packs two unsigned 16-bit components into each address word, the first in its low half.
    const auto address = [&](uint32_t operand) {
        const int slot =
            one_row ? one_row_guest_slot(in.opcode, operand) : static_cast<int>(operand);
        if (slot < 0) return b.uconst(0);   // the one row
        const auto k = static_cast<uint32_t>(slot);
        const Rdna2Inst& guest = one_row ? *one_row : in;
        if (!in.mimg_a16) return vread(mimg_address_vgpr(rs, guest, k));
        return emit_select_half(b, vread(mimg_address_vgpr(rs, guest, k / 2)), (k & 1u) != 0);
    };
    uint32_t coords[3] = {0, 0, 0};
    for (uint32_t k = 0; k < ncoord; k++) coords[k] = address(k);
    const uint32_t sample =
        ms ? address(ncoord) : 0;   // MSAA sample index = coord after the spatial ones
    const auto buffer_texel = [&] {
        return emit_linear_texel(b, coords,
                                 {res->width, res->height,
                                  ncoord != 3  ? 0u
                                  : res->depth ? res->depth
                                               : 1u},
                                 atomic_image_guest_layout(*res));
    };
    if (is_ld) {
        uint32_t out[4] = {0, b.uconst(0), b.uconst(0), b.uconst(1)};
        if (beside_atomics) {
            const auto texel = buffer_texel();
            out[0] = b.cbuf_atomic_rtn(Op_AtomicOr, texel.index, b.uconst(0), res->binding, true,
                                       texel.in_bounds, b.uconst(0));
        } else {
            b.image_read(res->binding, dim, arrayed, ncoord, coords, out, ms, sample);
        }
        // T# DST_SEL, forward (#4274): see storage_dst_sel.hpp.
        int channel[4];
        uint32_t constant[4];
        if (!storage_load_selects(res->swizzle, res->format, channel, constant)) {
            return refuse_here();
        }
        uint32_t routed_out[4];
        ir::lower_image_storage_load_selects(b, out, channel, constant, routed_out);
        if (!write_mimg_results(routed_out)) { return refuse_here(); }
    } else if (is_st) {
        // image_store: gather the VDATA VGPRs selected by dmask into an RGBA texel (channels
        // absent from dmask store as 0). Under a narrowed EXEC (e.g. a grid-tail bounds check),
        // the write is EXEC-predicated so inactive lanes don't write out-of-range texels.
        uint32_t vals[4] = {b.uconst(0), b.uconst(0), b.uconst(0), b.uconst(0)};
        if (!mimg_store_components(b, in, d16_float_resource, uint_texture, vread, vals)) {
            return refuse_here();
        }
        // T# DST_SEL, inverse (#4120): stored channel c receives the VDATA component whose
        // selector names c. See storage_dst_sel.hpp for the evidence and refusals.
        int source[4];
        if (!storage_store_sources(res->swizzle, components, in.mimg_dmask, source)) {
            return refuse_here();
        }
        uint32_t routed[4];
        ir::lower_image_storage_store_selects(b, vals, source, routed);
        if (beside_atomics) {
            const auto texel = buffer_texel();
            b.cbuf_atomic_rtn(Op_AtomicExchange, texel.index, routed[0], res->binding, true,
                              rs.exec_narrowed ? b.land(rs.exec, texel.in_bounds) : texel.in_bounds,
                              b.uconst(0));
            return true;
        }
        b.image_write(res->binding, dim, arrayed, ncoord, coords, routed, rs.exec_narrowed,
                      rs.exec);
    } else {
        // IMAGE_ATOMIC_SWAP/ADD reads its operand from VDATA. GLC=1 overwrites that VGPR
        // with the pre-operation texel; GLC=0 leaves VDATA unchanged. The helper's phi
        // preserves the old register value for EXEC-inactive lanes.
        const int vd = in.dst.value;
        const uint32_t old = vreg_old(b, rs, vd);
        const uint16_t atomic_op = spirv_atomic;
        // The next VGPR holds what a compare-and-swap expects to find.
        const uint32_t expected = compare_swap ? vread(vd + 1) : 0;
        uint32_t result;
        if (wide_atomic) {
            const auto texel = buffer_texel();
            const uint32_t active =
                rs.exec_narrowed ? b.land(rs.exec, texel.in_bounds) : texel.in_bounds;
            const uint32_t before = b.cbuf_atomic_x2_rtn(
                atomic_op, texel.index, b.u64_from_lohi(vread(vd), vread(vd + 1)), res->binding,
                active, b.u64_from_lohi(old, vreg_old(b, rs, vd + 1)));
            if (in.mimg_glc) {
                rs.vreg[vd] = b.u64_lo(before);
                rs.vreg[vd + 1] = b.u64_hi(before);
            }
            return true;
        }
        if (atomic_buffer) {
            // The buffer holds the guest bytes (atomic_image_guest_layout), or layers tightly packed
            // in layer-major order. The layer MUST be in the bound as well as the
            // index: Vulkan leaves an out-of-bounds image atomic undefined, robust
            // buffer access does not cover atomics, and the 2D path's own comment
            // records that RADV can spend seconds in one before resetting the device.
            //
            // `width`, `height` and `depth` are baked into the module as OpConstants,
            // which is only safe because all three are part of the shader cache key, so
            // a module compiled for one extent can never be reused against a smaller
            // one: `gpu_executor.cpp` sets `compiled.width`/`height` under
            // `atomic_extent` (an R32_UINT single-component storage image -- exactly
            // this case) and `compiled.depth`/`img_dim` under `storage_image`, and
            // `ShaderResourceCompileKey` has a defaulted member-wise `operator==`. Check
            // that still holds before baking a fourth quantity in here.
            const auto texel = buffer_texel();
            const uint32_t active =
                rs.exec_narrowed ? b.land(rs.exec, texel.in_bounds) : texel.in_bounds;
            result = compare_swap ? b.cbuf_atomic_compare_swap_rtn(texel.index, vread(vd), expected,
                                                                   res->binding, true, active, old)
                                  : b.cbuf_atomic_rtn(atomic_op, texel.index, vread(vd),
                                                      res->binding, true, active, old);
        } else {
            result = b.image_atomic_u32(atomic_op, res->binding, ncoord, coords, vread(vd),
                                        rs.exec_narrowed, rs.exec, old, expected);
        }
        if (in.mimg_glc) rs.vreg[vd] = result;
    }
    return true;
}
// NOLINTEND(concurrency-mt-unsafe)
}   // namespace prosper::gpu::ir
