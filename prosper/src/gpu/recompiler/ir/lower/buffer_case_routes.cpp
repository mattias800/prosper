// buffer_case_routes.cpp — MUBUF/MTBUF admission around the access (buffer_case_routes.hpp).
#include "gpu/recompiler/ir/lower/buffer_case_routes.hpp"

#include "gpu/recompiler/gta5/rdna2_gta5_cf9200_contract.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_compute_contracts.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_packed_pointer.hpp"
#include "gpu/recompiler/ir/lower/buffer_access_routes.hpp"
#include "gpu/recompiler/ir/lower/buffer_opcode_case_routes.hpp"
#include "gpu/recompiler/ir/ops/smem_index.hpp"

#include <cstdlib>
#include <vector>

namespace prosper::gpu::ir {

bool BufferCaseRoutes::lower() {
    // Untyped buffer LOAD — the per-lane fetch mechanism (vertex fetch et al.). Modeled as a
    // per-lane load from the bound constant buffer: byte addr = (offen ? VADDR : 0) + SOFFSET
    // + inst-offset; index = addr>>2; N dwords -> VDATA..+N-1. Descriptor (SRSRC), idxen*stride,
    // and the format-converting buffer_load_format_* variants are deferred. Compute-only (cbuf).
    // LDS bit set = transfer between LDS and memory instead of VGPRs (ISA Table 98). The
    // VDATA VGPRs stay untouched on hardware and the data lands in LDS — translating it as
    // a VGPR load would clobber a live register AND drop the LDS write. Reject until a
    // buffer->LDS model exists.
    if (in.fmt == Rdna2Format::MUBUF && in.mubuf_lds) {
        ok = false;
        return true;
    }
    // MTBUF opcodes 8..15 pack D16 results/inputs two per VGPR. Reusing the ordinary or raw
    // MUBUF cases below would silently apply the wrong register layout, so fail closed until
    // that packing is modeled.
    if (in.fmt == Rdna2Format::MTBUF && in.opcode >= 8u) {
        ok = false;
        return true;
    }
    // TFE appends a fault/status result after the data VGPRs. Dropping that write can corrupt
    // later register consumers, so reject until status-return semantics are implemented.
    if ((in.fmt == Rdna2Format::MUBUF && in.mubuf_tfe) ||
        (in.fmt == Rdna2Format::MTBUF && in.mtbuf_tfe)) {
        ok = false;
        return true;
    }
    if (auto routed = ir::BufferOpcodeCaseRoutes{in, n, raw_subword, raw_bits, raw_signed,
                                                 is_format, is_store, is_atomic, atomic_op,
                                                 is_atomic_fminmax, atomic_fmin, is_atomic_x2, ok}
                          .classify())
        return *routed;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): existing diagnostic read, moved with its case.
    buf_op.on = std::getenv("PROSPER_DBG") != nullptr;
    offset = in.literal & 0xFFFu;
    offen = (in.literal >> 12) & 1u;
    idxen = (in.literal >> 13) & 1u;
    // GLC/DLC ordinary loads must observe device-visible writes rather than a cached value;
    // GLC ordinary stores publish through the device cache. Atomics retain their existing
    // Device/AcquireRelease operands and GLC's separate return-pre-op-value contract below.
    coherent_load = !is_store && !is_atomic && (in.mubuf_glc || in.mubuf_dlc);
    coherent_store = is_store && in.mubuf_glc;
    if (auto routed = packed_pointer_atomic()) return *routed;
    if (auto routed = embedded_table()) return *routed;
    // A proven PC-relative table is self-contained shader data and needs no runtime resource
    // bindings. Only external buffer accesses require the stage's SMEM/MUBUF resource gate.
    // Keep this check after the fold so resource-free graphics shaders (Astro Bot's loading VS)
    // can consume their embedded lookup table without making unresolved V# accesses permissive.
    if (!allow_smem) {
        buf_op.how = "reject-no-smem";
        ok = false;
        return true;
    }
    if (is_format) {
        if (auto routed = resolve_format()) return *routed;
    } else if (rt) {
        if (auto routed = resolve_raw()) return *routed;
    }
    return access();
}

std::optional<bool> BufferCaseRoutes::packed_pointer_atomic() {
    if (b.indirect_buffer_dispatch_validated && rdna2_gta5_packed_pointer_atomic_site(in)) {
        // The exact producer at pc347 forces V# stride 256 and pc349..351 set
        // NUM_RECORDS=1, so pc355's qword at byte 24 is in bounds. Its scalar raw-pointer
        // resource was separately proven readable+writable through byte 31 and expanded to
        // that exact binding range. Emit one true qword OR; GLC=0 preserves v0:v1.
        if (!is_atomic_x2 || atomic_op != Op_AtomicOr || is_store || in.mubuf_glc ||
            !b.storage_buffer_int64_atomics || b.indirect_buffer_atomic_binding == UINT32_MAX ||
            b.indirect_buffer_atomic_byte_offset != offset || (offset & 7u) != 0u) {
            buf_op.how = "reject-packed-pointer-atomic";
            ok = false;
            return true;
        }
        const auto lo = rs.vreg.find(in.dst.value);
        const auto hi = rs.vreg.find(in.dst.value + 1);
        if (lo == rs.vreg.end() || hi == rs.vreg.end()) {
            buf_op.how = "reject-packed-pointer-atomic";
            ok = false;
            return true;
        }
        const uint32_t value = b.u64_from_lohi(lo->second, hi->second);
        const uint32_t access = rs.exec_narrowed ? rs.exec : b.btrue();
        (void)b.cbuf_atomic_x2_rtn(Op_AtomicOr, b.uconst(offset / 8u), value,
                                   b.indirect_buffer_atomic_binding, access, b.uconst64(0u));
        buf_op.how = "packed-pointer-atomic";
        return true;
    }
    return std::nullopt;
}

std::optional<bool> BufferCaseRoutes::embedded_table() {
    // PC-relative EMBEDDED TABLE (#273): this load's V# was built from s_getpc_b64 and the
    // table bytes live inside the shader blob — detect_pcrel_tables already copied them out.
    // Fold to a compile-time constant lookup: dword index = (inst offset + offen VADDR) >> 2;
    // out-of-range indexes read 0 (the hardware's OOB contract for a bounded V#).
    //
    // The TYPED consumer of the same idiom (#2859) folds identically. Sonic Frontiers' three
    // Cyber Space scene kernels build the V# exactly as above and read it with
    // `tbuffer_load_format_x v, v, s[0:3], 0 offen` at BUF_FMT 22 (`32_FLOAT`), twice each --
    // so the untyped-only guard, not the idiom, is what refused them. detect_pcrel_tables
    // admits an MTBUF site only when its format stores 32 bits per component and its
    // component count matches the opcode, which makes the typed fetch a raw dword copy; that
    // proof is what licenses relaxing `is_format` here, and only for a pc it recorded.
    const bool mtbuf_pcrel_fold =
        in.fmt == Rdna2Format::MTBUF && rs.mtbuf_pcrel_tables.count(in.pc) != 0;
    if ((!is_format || mtbuf_pcrel_fold) && !is_store && !is_atomic && !raw_subword) {
        const auto& pcrel_tables = mtbuf_pcrel_fold ? rs.mtbuf_pcrel_tables : rs.mubuf_pcrel_tables;
        auto pt = pcrel_tables.find(in.pc);
        if (pt != pcrel_tables.end()) {
            const std::vector<uint32_t>& tab = pt->second;
            uint32_t addr = b.uconst(offset);
            if (offen) {
                Operand ov{OperandKind::VGPR, in.src[0].value};
                addr = b.ibin(Op_IAdd, addr, val(ov));
            }
            uint32_t idx = b.ibin(Op_ShiftRightLogical, addr, b.uconst(2));
            // ISA 70648 section 8.1: formatted loads are bounded all-or-nothing.
            // Subtract on the host first so a large guest address cannot wrap the check.
            // MTBUF uses identity DST_SEL (Table 31), so no SEL_1 exception applies here.
            uint32_t format_in_bounds = 0;
            if (mtbuf_pcrel_fold)
                format_in_bounds =
                    n <= tab.size()
                        ? b.ucmp(Op_ULessThanEqual, addr, b.uconst((uint32_t(tab.size()) - n) * 4u))
                        : b.bfalse();
            const auto constant_word = build_smem_constant_word(tab);
            for (uint32_t k = 0; k < n; k++) {
                int d = in.dst.value + (int)k;
                uint32_t old = vreg_old(b, rs, d);
                const uint32_t kidx = emit_smem_index_value(b, build_smem_component_index(k), idx);
                uint32_t acc = emit_smem_index_value(b, constant_word, kidx);   // OOB -> 0
                if (mtbuf_pcrel_fold) acc = b.sel(format_in_bounds, acc, b.uconst(0));
                rs.vreg[d] = acc;
                predicate_write(b, rs, d, old);
            }
            buf_op.how = "pcrel-table";
            return true;
        }
    }
    return std::nullopt;
}

std::optional<bool> BufferCaseRoutes::wide_atomic_shape() {
    const bool zero_soffset = (in.src[2].kind == OperandKind::Special && in.src[2].value == 125) ||
                              (in.src[2].kind == OperandKind::InlineInt && in.src[2].value == 0);
    const bool exact_shape =
        b.storage_buffer_int64_atomics && resolved_buffer && resolved_buffer->fetch_pc == in.pc &&
        resolved_buffer->table_index_count == 0u && resolved_buffer->stride == 8u &&
        resolved_buffer->atomic_x2_record_count != 0u &&
        resolved_buffer->atomic_x2_record_count <= 0x02000000u &&
        static_cast<uint64_t>(resolved_buffer->atomic_x2_record_count) * 8u ==
            resolved_buffer->size &&
        (resolved_buffer->gpu_addr & 7u) == 0u && !offen && zero_soffset &&
        // Without an index the front end binds the one qword at the constant offset.
        (idxen ? offset == 0u && in.src[0].kind == OperandKind::VGPR
               : resolved_buffer->atomic_x2_record_count == 1u) &&
        !in.mubuf_dlc && !in.mubuf_lds && (in.words[0] & 0x00020000u) == 0u &&
        (in.words[1] & 0x00e00000u) == 0u;
    if (!exact_shape) {
        ok = false;
        return true;
    }
    atomic_x2_record_count = resolved_buffer->atomic_x2_record_count;
    return std::nullopt;
}

std::optional<bool> BufferCaseRoutes::reserved_or_stored_selector(const uint32_t (&dst_sel)[4]) {
    // SQ_SEL 2 and 3 are reserved. Fail visible rather than guess a meaning for them.
    for (uint32_t k = 0; k < n && k < 4u; ++k)
        if (dst_sel[k] == 2u || dst_sel[k] == 3u) {
            buf_op.how = "reject-dst-sel-reserved";
            ok = false;
            return true;
        }
    // Table 31 says BUFFER_STORE_FORMAT_* takes DST SEL from the resource too, so the
    // reject below is a known GAP rather than a settled contract -- it is the DIRECTION
    // the document does not spell out that stops it. For a store the mapping runs the
    // other way (which VDATA channel supplies each stored component), and a constant
    // selector has no stated meaning on the way OUT at all. Rejecting drops the store
    // visibly; applying the load's mapping unchanged would write components in the wrong
    // order into guest memory, which nothing downstream could detect (#3549).
    // CONFIDENCE: LOW on store routing.
    //
    // It is narrower than `dst_sel_routed` on purpose, and the difference is the common
    // case rather than a corner: only a selector among components that PHYSICALLY EXIST
    // can change the stored bytes. A three-component format's canonical selector is
    // X/Y/Z/1 (0x3AC) -- the routine encoding every driver emits, and the shape GTA V's
    // tables carry (#2481) -- whose SQ_SEL_1 in the W slot names no stored component at
    // all. Gating the store on `dst_sel_routed` would have rejected every
    // buffer_store_format_xyzw through an ordinary three-component descriptor, turning
    // this fix into a draw-dropping regression wearing a fail-visible label.
    if (is_store) {
        const uint32_t stored = fmt_ncomp < n ? fmt_ncomp : n;
        for (uint32_t k = 0; k < stored && k < 4u; ++k)
            if (dst_sel[k] != k + 4u) {
                buf_op.how = "reject-dst-sel-store";
                ok = false;
                return true;
            }
    }
    return std::nullopt;
}

bool BufferCaseRoutes::access() {
    if (raw_subword) {
        if (raw_bits == 8)
            fmt = raw_signed ? DataFormat::Sint8 : DataFormat::Uint8;
        else
            fmt = raw_signed ? DataFormat::Sint16 : DataFormat::Uint16;
    }
    // The checkpoint array ABI models read-only raw buffer accesses. Typed MUBUF default-fill
    // and descriptor swizzle semantics need per-selected-entry treatment; stores and atomics
    // additionally need writeback authority. Reject all three before any helper can form an
    // access through the array variable.
    if (resolved_buffer && resolved_buffer->table_index_count != 0u &&
        (is_format || is_store || is_atomic)) {
        ok = false;
        return true;
    }
    // A larger window is taken only for a raw access (oversize_buffer_window.hpp), but the same V#
    // may resolve to it here for a formatted store.
    if (is_format && is_store && resolved_buffer && resolved_buffer->size > kPlainBufferBytes) {
        buf_op.how = "reject-formatted-store-to-raw-window";
        ok = false;
        return true;
    }
    if (is_atomic_x2) {
        if (auto routed = wide_atomic_shape()) return *routed;
    }
    // else (rt == nullptr): table-less offline compute shell (recompile_valu without a resource
    // table — the unit-test harness). Keep the legacy single-cbuf convention: binding 2, stride 0.
    // The live graphics path can never reach here table-less: recompile_vertex/recompile_fragment
    // set allow_smem = (rt != nullptr), so MUBUF already rejected above when rt is null there.
    const bool packed_10_11_11 = fmt == DataFormat::Float10_11_11;
    const bool packed_2_10_10_10 =
        fmt == DataFormat::Unorm2_10_10_10 || fmt == DataFormat::Snorm2_10_10_10 ||
        fmt == DataFormat::Uint2_10_10_10 || fmt == DataFormat::Sint2_10_10_10;
    const bool packed_word = packed_10_11_11 || packed_2_10_10_10;
    const uint32_t comp_bytes = data_format_bytes(fmt);
    if (!packed_word && comp_bytes == 0) {   // unknown / unsupported
        buf_op.how = "reject-unknown-format";
        ok = false;
        return true;
    }
    // Per-component decode. 4-byte formats (Float32/Uint32/Sint32) are a raw dword load — no
    // conversion in our bit model. Sub-dword formats are unpacked: UNORM/SNORM normalize an
    // integer field, Float16 unpacks a packed half. num_components components pack tightly.
    const bool packed = packed_word || comp_bytes < 4;
    bool is_snorm = (fmt == DataFormat::Snorm8 || fmt == DataFormat::Snorm16 ||
                     fmt == DataFormat::Snorm2_10_10_10);
    bool is_half = (fmt == DataFormat::Float16);
    // Integer sub-dword formats deliver the raw (un-normalized) INTEGER in the VGPR — the
    // hardware's UINT/SINT format-load contract. DOLL's skinned scene VS fetches its bone
    // indices as Uint8 x4 (stride 8, paired with Unorm8 weights); rejecting them dropped
    // every scene-geometry draw (#273). Zero-/sign-extend the field; no normalization.
    bool is_uint = (fmt == DataFormat::Uint8 || fmt == DataFormat::Uint16 ||
                    fmt == DataFormat::Uint2_10_10_10);
    bool is_sint = (fmt == DataFormat::Sint8 || fmt == DataFormat::Sint16 ||
                    fmt == DataFormat::Sint2_10_10_10);
    // A buffer_load_FORMAT whose V# type is a sub-dword integer (Uint8/Sint8/Uint16/Sint16)
    // reads tightly-packed integer components at a RUNTIME byte address — exactly like the raw
    // buffer_load_ubyte/ushort path, NOT the descriptor-defined statically-aligned packing the
    // norm/half formats use. DOLL's post-process LUT compute kernels index a stride-1 Uint8
    // table this way (`buffer_load_format_x v, vIDX, V#`, idxen), which the aligned packed path
    // below wrongly rejected as unaligned. Handle it with a runtime byte/halfword extract.
    const bool int_subword =
        is_format && !raw_subword && (is_uint || is_sint) && (comp_bytes == 1 || comp_bytes == 2);
    const bool zero_soffset = (in.src[2].kind == OperandKind::Special && in.src[2].value == 125) ||
                              (in.src[2].kind == OperandKind::InlineInt && in.src[2].value == 0);
    // Vulkan exposes storage buffers as u32 arrays in Prosper's portable ABI. Admit a guest range
    // below one dword only for a one-record scalar format fetch (UINT16/FLOAT16 in Plucky Squire,
    // UINT8 in Demon's Souls' tile lighting): the original element index itself is checked against
    // zero, the sole load is constant dword 0, and the host supplies zeros above the record. No
    // raw/store/atomic/offset variant can inherit this contract.
    const StorageBufferTailSemantic one_record_tail_semantic =
        resolved_buffer ? storage_buffer_tail_semantic(resolved_buffer->format)
                        : StorageBufferTailSemantic::None;
    const uint32_t tail_bytes = storage_buffer_tail_record_bytes(one_record_tail_semantic);
    const bool one_record_tail =
        in.fmt == Rdna2Format::MUBUF && in.opcode == 0u && n == 1u &&
        one_record_tail_semantic != StorageBufferTailSemantic::None &&
        resolved_buffer->num_components == 1u && resolved_buffer->stride == tail_bytes &&
        resolved_buffer->size == tail_bytes && idxen && !offen && offset == 0u && zero_soffset &&
        !folded_vfetch && in.src[0].kind == OperandKind::VGPR;
    // V# DST_SEL channel routing (#2869). The descriptor names, per RETURNED channel, which
    // STORED component it takes -- SQ_SEL 4/5/6/7 = R/G/B/A -- or that the channel is the
    // constant 0 (SQ_SEL_0) or the constant 1 (SQ_SEL_1); 2 and 3 are reserved. WHICH ops
    // apply it is not a matter of inference: RDNA2 ISA (document 70648) sec. 8.1.4 "Buffer
    // Data" states "Dst_sel comes from the resource, but is ignored for many operations", and
    // its Table 31 "Buffer Instructions" gives the whole partition in one column --
    //
    //     BUFFER_LOAD_FORMAT_* / BUFFER_STORE_FORMAT_*  ->  DST SEL = resource
    //     TBUFFER_LOAD_FORMAT_* / TBUFFER_STORE_FORMAT_* -> DST SEL = identity
    //     BUFFER_LOAD_<type> / BUFFER_STORE_<type> / BUFFER_ATOMIC_* -> DST SEL = identity
    //
    // -- where the same table defines identity as "X000, XY00, XYZ0, or XYZW" by the data
    // format's component count. So MTBUF is genuinely exempt, which is why this is gated on
    // MUBUF and not merely on `is_format`, and a raw load ignores the field entirely. That
    // also reconciles the two comments #2869 was filed over: both were true, of different
    // instruction families. Until this landed no format lowering consulted `res->swizzle` at
    // all (and no V# ever populated it), so a routed MUBUF descriptor returned the STORED
    // order -- a plausible wrong picture, with no reject and no diagnostic.
    uint32_t dst_sel[4] = {4u, 5u, 6u, 7u};
    bool dst_sel_routed = false;   // some requested channel is not its identity source
    if (is_format && in.fmt == Rdna2Format::MUBUF && resolved_buffer) {
        for (uint32_t k = 0; k < 4u; ++k) dst_sel[k] = resolved_buffer->swizzle[k];
        for (uint32_t k = 0; k < n && k < 4u; ++k)
            if (dst_sel[k] != k + 4u) dst_sel_routed = true;
        buf_op.dst_sel_word = (dst_sel[0] & 7u) | ((dst_sel[1] & 7u) << 3) |
                              ((dst_sel[2] & 7u) << 6) | ((dst_sel[3] & 7u) << 9);
    }
    if (dst_sel_routed) {
        if (auto routed = reserved_or_stored_selector(dst_sel)) return *routed;
    }
    return ir::BufferAccessRoutes{
        {b, rs, in, ok, allow_wave},
        {.fmt = fmt,
         .n = n,
         .comp_bytes = comp_bytes,
         .stride = stride,
         .offset = offset,
         .binding = binding,
         .atomic_x2_record_count = atomic_x2_record_count,
         .atomic_op = atomic_op,
         .fmt_ncomp = fmt_ncomp,
         .raw_bits = raw_bits,
         .one_record_tail_semantic = one_record_tail_semantic,
         .packed = packed,
         .packed_word = packed_word,
         .is_half = is_half,
         .is_uint = is_uint,
         .is_sint = is_sint,
         .raw_subword = raw_subword,
         .folded_vfetch = folded_vfetch,
         .idxen = idxen,
         .offen = offen,
         .is_store = is_store,
         .int_subword = int_subword,
         .dyn_vfetch = dyn_vfetch,
         .instance_vfetch = instance_vfetch,
         .indirect_pointer_descriptor_source = indirect_pointer_descriptor_source,
         .coherent_load = coherent_load,
         .gta5_selected_sbuffer_consumer = gta5_selected_sbuffer_consumer,
         .is_atomic_x2 = is_atomic_x2,
         .is_atomic = is_atomic,
         .is_atomic_fminmax = is_atomic_fminmax,
         .atomic_fmin = atomic_fmin,
         .coherent_store = coherent_store,
         .is_format = is_format,
         .packed_10_11_11 = packed_10_11_11,
         .is_snorm = is_snorm,
         .dst_sel_routed = dst_sel_routed,
         .one_record_tail = one_record_tail,
         .raw_signed = raw_signed,
         .dst_sel = dst_sel,
         .buf_op = {buf_op.how}}}
        .lower();
}

}   // namespace prosper::gpu::ir
